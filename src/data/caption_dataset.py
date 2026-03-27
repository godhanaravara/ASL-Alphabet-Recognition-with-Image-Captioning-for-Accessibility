import torch

class ImageCaptionDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer, max_length=128):
        """
        data: list of dictionaries => [{'label': 'A', 'caption': 'Index finger point up, thumb resting on side'}, ...]
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        item = self.data[idx]
        sign_label = item['label']
        caption = item['caption']
        
        prompt = f"describe how to sign the ASL letter {sign_label}"
        
        inputs = self.tokenizer(prompt, max_length=self.max_length, padding="max_length", truncation=True, return_tensors="pt")
        targets = self.tokenizer(caption, max_length=self.max_length, padding="max_length", truncation=True, return_tensors="pt")
        
        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "labels": targets.input_ids.squeeze()
        }
