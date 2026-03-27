# ASL Alphabet Recognition & Image Captioning for Accessibility

This project combines an **ASL Alphabet Classifier** (ResNet-18) with a **Zero-Shot Image Captioning** pipeline (HuggingFace BLIP-Large). It predicts the hand gesture and uses regex to extract handshape attributes to generate Text-to-Speech (TTS) templates for accessibility.

## Features
- **Classification**: Recognizes 29 ASL hand gestures using PyTorch's ResNet-18.
- **Captioning Pipeline**: Uses BLIP-Large for zero-shot extraction of handshapes and attributes.
- **TTS Templates**: Generates simple, pedagogical sign language instructions from the extracted attributes.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### End-to-End Inference
You only need to load the models once to process multiple signs. For a quick demo:

```bash
python app.py --image path/to/your/image.jpg --asl_model_path resnet18_asl_finetuned.pth
```
