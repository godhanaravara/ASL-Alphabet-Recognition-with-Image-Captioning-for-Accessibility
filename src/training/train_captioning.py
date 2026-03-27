import torch
from torch.utils.data import DataLoader
from transformers import AdamW
from tqdm import tqdm
from src.data.caption_dataset import ImageCaptionDataset

def train_t5_captioning(model, tokenizer, train_data, device, epochs=3, batch_size=4, lr=5e-5):
    """
    train_data: list of dicts with 'label' and 'caption'
    """
    dataset = ImageCaptionDataset(train_data, tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = AdamW(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Replace padding token id's of the labels by -100 so it's ignored by the loss
            labels[labels == tokenizer.pad_token_id] = -100
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        print(f"Epoch {epoch+1} average loss: {total_loss/len(loader):.4f}")
        
    return model
