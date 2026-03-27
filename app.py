import argparse
import torch
from src.data.asl_dataset import test_transform
from src.models.asl_model import get_asl_model
from src.models.caption_model import load_blip_model
from src.inference.predict import narrate_image_end_to_end

def main():
    parser = argparse.ArgumentParser(description="ASL Alphabet Recognition combined with Image Captioning")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    parser.add_argument("--asl_model_path", type=str, default="resnet18_asl.pth", help="Path to trained ASL model weights")
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # In a real setup, load the actual class list you saved during training.
    # For now, we mock the classes list for inference.
    mock_classes = [chr(i) for i in range(ord('A'), ord('Z')+1)] + ['del', 'nothing', 'space']
    mock_classes = sorted(mock_classes)
    
    print("Loading ASL Recognition model...")
    asl_model = get_asl_model(num_classes=29)
    try:
        asl_model.load_state_dict(torch.load(args.asl_model_path, map_location=device))
    except Exception as e:
        print(f"Warning: Could not load weights from {args.asl_model_path}. Using untrained ResNet-18.")
    asl_model = asl_model.to(device)
    asl_model.eval()
    
    print("Loading BLIP Captioning model...")
    blip_processor, blip_model = load_blip_model(device)
    
    print(f"\nProcessing image: {args.image}...\n")
    results = narrate_image_end_to_end(
        image_path=args.image,
        asl_model=asl_model,
        blip_processor=blip_processor,
        blip_model=blip_model,
        transform=test_transform,
        classes=mock_classes,
        device=device
    )
    
    print("="*50)
    print(f"Predicted Sign: {results['predicted_sign']}")
    print(f"Raw Caption: {results['raw_caption']}")
    print(f"TTS Template: {results['tts_template']}")
    print("="*50)

if __name__ == "__main__":
    main()
