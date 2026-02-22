import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import CombinedDeepfakeDataset
from models.fusion_model import FusionModel
import numpy as np
import random

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print("🎯 Fine-tuning ResNet on COMBINED dataset (FakeAVCeleb + FF++)")
    print(f"📱 Device: {DEVICE}")
    
    # Load both datasets
    both_config = [
        {
            'name': 'FakeAVCeleb',
            'frames_dir': 'data/frames',
            'audio_dir': 'data/audio_features',
            'labels_path': 'data/labels.csv'
        },
        {
            'name': 'FF++',
            'frames_dir': 'data_ffpp/frames',
            'audio_dir': 'data_ffpp/audio_features',
            'labels_path': 'data_ffpp/labels.csv'
        }
    ]
    
    print("\n📂 Loading combined dataset...")
    dataset = CombinedDeepfakeDataset(both_config, num_frames=5)
    print(f"✅ Loaded {len(dataset)} total samples")
    
    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # Load best model
    print("\n📥 Loading best ResNet model...")
    model = FusionModel().to(DEVICE)
    checkpoint = torch.load('best_resnet_progressive_stage2.pth', map_location=DEVICE)
    
    # Clean state dict
    state_dict = checkpoint['model_state_dict']
    unexpected_keys = ['audio_model.fc.weight', 'audio_model.fc.bias']
    for key in unexpected_keys:
        if key in state_dict:
            del state_dict[key]
    
    model.load_state_dict(state_dict, strict=False)
    print(f"✅ Loaded model (previous val acc: {checkpoint['val_acc']:.2f}%)")
    
    # Training with VERY low LR
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-6, weight_decay=1e-5)
    
    best_acc = checkpoint['val_acc']
    
    print("\n🚀 Fine-tuning on combined data...")
    for epoch in range(5):
        # Train
        model.train()
        for frames, mfccs, labels, _ in train_loader:
            frames, mfccs, labels = frames.to(DEVICE), mfccs.unsqueeze(1).to(DEVICE), labels.float().unsqueeze(1).to(DEVICE)
            
            optimizer.zero_grad()
            loss = criterion(model(frames, mfccs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        # Validate
        model.eval()
        correct, total = 0, 0
        fakeav_correct, fakeav_total = 0, 0
        ffpp_correct, ffpp_total = 0, 0
        
        with torch.no_grad():
            for frames, mfccs, labels, datasets in val_loader:
                frames, mfccs, labels = frames.to(DEVICE), mfccs.unsqueeze(1).to(DEVICE), labels.float().unsqueeze(1).to(DEVICE)
                preds = torch.sigmoid(model(frames, mfccs)) > 0.5
                
                # Overall
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                # Per dataset
                for i, dset in enumerate(datasets):
                    if dset == 'FakeAVCeleb':
                        fakeav_correct += (preds[i] == labels[i]).sum().item()
                        fakeav_total += 1
                    else:
                        ffpp_correct += (preds[i] == labels[i]).sum().item()
                        ffpp_total += 1
        
        acc = correct / total * 100
        fakeav_acc = fakeav_correct / fakeav_total * 100 if fakeav_total > 0 else 0
        ffpp_acc = ffpp_correct / ffpp_total * 100 if ffpp_total > 0 else 0
        
        print(f"\n📅 Epoch {epoch+1}/5")
        print(f"  Overall Val Acc: {acc:.2f}%")
        print(f"  FakeAVCeleb: {fakeav_acc:.2f}% | FF++: {ffpp_acc:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': acc,
                'fakeav_acc': fakeav_acc,
                'ffpp_acc': ffpp_acc
            }, 'best_resnet_combined_finetuned.pth')
            print(f"  ✅ New best model! ({acc:.2f}%)")
    
    print(f"\n🎉 Complete! Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()