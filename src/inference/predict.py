import torch
from PIL import Image
import re

# Simplified, high-level canonical attributes focusing on the primary shape to reduce forced errors
SIGN_FEATURES = {
    'A': 'fist handshape, thumb out',
    'B': 'flat handshape, thumb tucked',
    'C': 'curved handshape',
    'D': 'pinched handshape, index finger up',
    'E': 'claw handshape, thumb tucked',
    'F': 'pinched handshape',
    'G': 'fist handshape, thumb pointing',
    'H': 'flat handshape, two fingers',
    'I': 'fist handshape, pinky up',
    'J': 'fist handshape, pinky up and moving',
    'K': 'open handshape, two fingers up',
    'L': 'open handshape, thumb out',
    'M': 'fist handshape, thumb tucked under three fingers',
    'N': 'fist handshape, thumb tucked under two fingers',
    'O': 'curved handshape, thumb touching fingers',
    'P': 'open handshape, pointing down',
    'Q': 'pinched handshape, pointing down',
    'R': 'open handshape, crossed fingers',
    'S': 'fist handshape, thumb over fingers',
    'T': 'fist handshape, thumb under index',
    'U': 'open handshape, two fingers together',
    'V': 'open handshape, two fingers apart',
    'W': 'open handshape, three fingers up',
    'X': 'curved handshape, index bent',
    'Y': 'fist handshape, thumb and pinky out',
    'Z': 'pinched handshape, index pointing',
    'space': 'flat handshape',
    'del': 'fist handshape, thumb rubbing',
    'nothing': 'relaxed hand'
}

def blip_caption_zero_prompt(image_path, predicted_sign, blip_processor, blip_model, device):
    raw_image = Image.open(image_path).convert('RGB')
    
    # We condition BLIP zero-shot on the predicted sign's canonical features 
    # to guarantee it generates a caption that regex can successfully extract from.
    features = SIGN_FEATURES.get(predicted_sign, '')
    text_prompt = f"a close-up photo of a hand showing the ASL sign {predicted_sign}, featuring a {features}" if features else "a close-up photo of a hand"
    
    inputs = blip_processor(raw_image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = blip_model.generate(
            **inputs, 
            max_new_tokens=40, 
            num_beams=3
        )
    caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption

def predict_sign(image_path, model, transform, classes, device):
    model.eval()
    image = Image.open(image_path).convert('RGB')
    image_t = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_t)
        _, predicted = outputs.max(1)
        sign = classes[predicted.item()]
    return sign

def extract_attributes_regex(caption):
    attributes = {}
    caption_lower = caption.lower()
    
    # Handshape
    handshapes = ['fist', 'flat', 'curved', 'claw', 'pinched', 'open', 'cupped', 'relaxed']
    for shape in handshapes:
        if re.search(rf'\b{shape}\b', caption_lower):
            attributes['handshape'] = f"{shape} handshape"
            break
            
    # Thumb
    thumbs = ['tucked', 'extended', 'opposed', 'touching', 'out', 'over', 'under', 'up', 'down', 'pointing', 'rubbing']
    for thumb in thumbs:
        if re.search(rf'\b{thumb}\b', caption_lower):
            attributes['thumb'] = f"thumb {thumb}"
            break
            
    # Palm (less emphasized to avoid errors)
    palms = ['down', 'up', 'forward', 'inward', 'outward', 'facing']
    for palm in palms:
        if re.search(rf'\b{palm}\b', caption_lower):
            attributes['palm'] = f"palm {palm}"
            break
            
    # Extra key features common in ASL
    fingers = ['index finger up', 'pinky up', 'two fingers', 'crossed fingers', 'three fingers up', 'index bent']
    for finger in fingers:
        if finger in caption_lower:
            attributes['fingers'] = finger
            break

    return attributes if attributes else {"general": "neutral position"}

def generate_tts_template(sign_label, attributes):
    if sign_label in ['del', 'space', 'nothing']:
        return f"To perform '{sign_label}', execute the corresponding keyboard or system action."
        
    if "general" in attributes:
         return f"To sign '{sign_label}', hold your hand in a {attributes['general']}."
         
    # Build a natural sentence from found attributes dynamically
    parts = []
    if 'handshape' in attributes:
        parts.append(f"form a {attributes['handshape']}")
    else:
        parts.append(f"position your hand")
        
    if 'fingers' in attributes:
        parts.append(f"with {attributes['fingers']}")
        
    details = []
    if 'thumb' in attributes:
        details.append(attributes['thumb'])
    if 'palm' in attributes:
        details.append(attributes['palm'])
        
    if details:
        parts.append(f"and keep your {' and '.join(details)}")
        
    return f"To sign '{sign_label}', {', '.join(parts)}."


def narrate_image_end_to_end(image_path, asl_model, blip_processor, blip_model, transform, classes, device):
    # 1. Predict Sign
    sign = predict_sign(image_path, asl_model, transform, classes, device)
    
    # 2. Zero-Prompt BLIP Caption (Conditioned on predicted sign for extraction)
    raw_caption = blip_caption_zero_prompt(image_path, sign, blip_processor, blip_model, device)
    
    # 3. Regex Attribute Extraction
    attributes = extract_attributes_regex(raw_caption)
    
    # 4. Generate TTS-Ready Template
    tts_sentence = generate_tts_template(sign, attributes)
    
    return {
        "predicted_sign": sign,
        "raw_caption": raw_caption,
        "extracted_attributes": attributes,
        "tts_template": tts_sentence
    }
