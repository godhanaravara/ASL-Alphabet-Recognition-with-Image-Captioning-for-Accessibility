import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import kagglehub

IMG_SIZE = 224

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

class ASLDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "path"]
        label = int(self.df.loc[idx, "label"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

def get_data_loaders(batch_size=64):
    """
    Downloads the dataset from Kaggle, prepares the train/test splits,
    and returns DataLoaders alongside the list of classes.
    """
    path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    train_dir = os.path.join(path, "asl_alphabet_train", "asl_alphabet_train")
    
    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    
    image_paths, labels = [], []
    for cls in classes:
        cls_dir = os.path.join(train_dir, cls)
        for name in os.listdir(cls_dir):
            p = os.path.join(cls_dir, name)
            if os.path.isfile(p) and p.lower().endswith((".png", ".jpg", ".jpeg")):
                image_paths.append(p)
                labels.append(class_to_idx[cls])
                
    df = pd.DataFrame({"path": image_paths, "label": labels}).sample(frac=1, random_state=42).reset_index(drop=True)
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    
    train_dataset = ASLDataset(train_df, train_transform)
    test_dataset  = ASLDataset(test_df,  test_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=False, persistent_workers=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size*2, shuffle=False,
        num_workers=0, pin_memory=False, persistent_workers=False
    )
    
    return train_loader, test_loader, classes, class_to_idx
