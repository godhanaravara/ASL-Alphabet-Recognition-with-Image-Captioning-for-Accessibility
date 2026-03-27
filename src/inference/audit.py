import os
import sys
import pandas as pd
import torch
from tqdm import tqdm

# Add the project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.data.asl_dataset import get_data_loaders, test_transform
from src.models.asl_model import get_asl_model
from src.models.caption_model import load_blip_model
from src.inference.predict import narrate_image_end_to_end

def run_audit(sample_size=None, output_csv="audit_report.csv"):
    print("Loading data...")
    train_loader, test_loader, classes, class_to_idx = get_data_loaders(batch_size=1)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("Loading ASL Recognition Model...")
    asl_model = get_asl_model(len(classes)).to(device)
    weights_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../asl_resnet18.pth'))
    if os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location=device)
        if "model_state" in checkpoint:
            asl_model.load_state_dict(checkpoint["model_state"])
        else:
            asl_model.load_state_dict(checkpoint)
    else:
        print(f"Warning: Could not find model weights at {weights_path}")
            
    asl_model.eval()
    
    print("Loading Zero-Prompt BLIP-Large Captioning Model...")
    blip_processor, blip_model = load_blip_model(device)
    
    df_test = test_loader.dataset.df
    if sample_size and sample_size < len(df_test):
        df_sample = df_test.sample(sample_size, random_state=42).reset_index(drop=True)
    else:
        df_sample = df_test
        
    results = []
    print(f"Starting modular batch audit on {len(df_sample)} images...")
    
    for idx, row in tqdm(df_sample.iterrows(), total=len(df_sample)):
        img_path = row['path']
        true_label_idx = row['label']
        true_sign = classes[int(true_label_idx)]
        
        try:
            narrative = narrate_image_end_to_end(
                image_path=img_path,
                asl_model=asl_model,
                blip_processor=blip_processor,
                blip_model=blip_model,
                transform=test_transform,
                classes=classes,  
                device=device
            )
            
            results.append({
                "ImagePath": img_path,
                "TrueLabel": true_sign,
                "PredictedSign": narrative["predicted_sign"],
                "RawCaption": narrative["raw_caption"],
                "ExtractedHandshape": narrative["extracted_attributes"]["handshape"],
                "ExtractedThumb": narrative["extracted_attributes"]["thumb"],
                "ExtractedPalm": narrative["extracted_attributes"]["palm"],
                "TTSTemplate": narrative["tts_template"]
            })
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            
    audit_df = pd.DataFrame(results)
    
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../' + output_csv))
    audit_df.to_csv(output_path, index=False)
    print(f"Audit complete! Report saved to {output_path}")
    
    if len(audit_df) > 0:
        accuracy = (audit_df["TrueLabel"] == audit_df["PredictedSign"]).mean()
        print(f"Audit ResNet-18 Accuracy: {accuracy:.2%}")

if __name__ == "__main__":
    # Feel free to change sample_size to None to run on the entire test set!
    run_audit(sample_size=5, output_csv="caption_audit_report.csv")
