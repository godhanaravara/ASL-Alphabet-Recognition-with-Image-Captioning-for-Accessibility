import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

def get_asl_model(num_classes=29, unfreeze_layer4=True):
    """
    Loads ResNet-18, replaces the final layer, and configures freezing.
    """
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    
    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False
        
    # Unfreeze layer4 if requested
    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Replace final layer to match class count
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    return model
