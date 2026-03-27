import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

def load_blip_model(device):
    # Load BLIP-Large for zero-shot caption generation
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to(device)
    return processor, model
