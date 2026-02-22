import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import DeepfakeDataset
import os
import numpy as np
import random
import argparse

# Import all three models
from models.fusion_model import FusionModel
from models.efficientnet_fusion import EfficientNetFusionModel
from models.vit_fusion import ViTFusionModel  # Add this line

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, 
                        choices=['resnet', 'efficientnet', 'vit'],  # Add 'vit' here
                        help='Model to train')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    return parser.parse_args()

def main():
    args = get_args()
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")
    
    # Load dataset
    print("Loading dataset...")
    dataset = DeepfakeDataset("data")
    print(f"Dataset loaded with {len(dataset)} samples")
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Initialize model based on choice
    if args.model == 'resnet':
        model = FusionModel().to(DEVICE)
        save_name = "resnet_model"
        print("Initializing ResNet18 + CNN model...")
    elif args.model == 'efficientnet':
        model = EfficientNetFusionModel(pretrained=True).to(DEVICE)
        save_name = "efficientnet_model"
        print("Initializing EfficientNet + LSTM model...")
    else:  # vit
        model = ViTFusionModel().to(DEVICE)  # pretrained not needed for ViT
        save_name = "vit_model"
        print("Initializing Vision Transformer + Audio Transformer model...")
    
    # Print model size
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_val_acc = 0
    
    # Training loop
    for epoch in range(args.epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for images, mfccs, labels in train_loader:
            images = images.to(DEVICE)
            mfccs = mfccs.unsqueeze(1).to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images, mfccs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            
            # Calculate training accuracy
            predictions = torch.sigmoid(outputs) > 0.5
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total * 100
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        
        with torch.no_grad():
            for images, mfccs, labels in val_loader:
                images = images.to(DEVICE)
                mfccs = mfccs.unsqueeze(1).to(DEVICE)
                labels = labels.float().unsqueeze(1).to(DEVICE)
                
                outputs = model(images, mfccs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                predictions = torch.sigmoid(outputs) > 0.5
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)
        
        avg_val_loss = val_loss / len(val_loader)
        accuracy = val_correct / val_total * 100
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {avg_val_loss:.4f}, Val Acc: {accuracy:.2f}%")
        
        # Save best model
        if accuracy > best_val_acc:
            best_val_acc = accuracy
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': accuracy,
                'val_loss': avg_val_loss,
                'model_type': args.model
            }, f"best_{save_name}.pth")
            print(f"✅ Saved new best model with {accuracy:.2f}%")
    
    print(f"\nTraining completed! Best {args.model} accuracy: {best_val_acc:.2f}%")

if __name__ == "__main__":
    main()