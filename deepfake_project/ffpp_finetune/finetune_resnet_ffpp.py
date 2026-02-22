import sys
import os
# Add the parent directory to Python path so we can import from there
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import CombinedDeepfakeDataset  # Note: combined_dataset, not dataset
from models.fusion_model import FusionModel
import numpy as np
import random

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed()
    print("🎯 Fine-tuning ResNet on FF++ only")
    print(f"📱 Device: {DEVICE}")
    
    # Get the base directory (project root)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"📂 Project root: {base_dir}")
    
    # Use absolute paths
    ffpp_config = [{
        'name': 'FF++',
        'frames_dir': os.path.join(base_dir, 'data_ffpp', 'frames'),
        'audio_dir': os.path.join(base_dir, 'data_ffpp', 'audio_features'),
        'labels_path': os.path.join(base_dir, 'data_ffpp', 'labels.csv')
    }]
    
    print("\n📂 Loading FF++ dataset...")
    print(f"  Frames dir: {ffpp_config[0]['frames_dir']}")
    print(f"  Audio dir: {ffpp_config[0]['audio_dir']}")
    print(f"  Labels: {ffpp_config[0]['labels_path']}")
    
    # Check if paths exist
    if not os.path.exists(ffpp_config[0]['frames_dir']):
        print(f"❌ Frames directory not found!")
        return
    if not os.path.exists(ffpp_config[0]['audio_dir']):
        print(f"❌ Audio directory not found!")
        return
    if not os.path.exists(ffpp_config[0]['labels_path']):
        print(f"❌ Labels file not found!")
        return
    
    dataset = CombinedDeepfakeDataset(ffpp_config, num_frames=5)
    
    if len(dataset) == 0:
        print("❌ No samples loaded! Check your data.")
        return
    
    print(f"✅ Loaded {len(dataset)} samples")
    
    # Split 80-20
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    print(f"  Train: {train_size} videos")
    print(f"  Val: {val_size} videos")
    
    # Load your best ResNet model
    print("\n📥 Loading best ResNet model...")
    model_path = os.path.join(base_dir, 'best_resnet_progressive_stage2.pth')
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    model = FusionModel().to(DEVICE)

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE)

    # Remove unexpected keys from state dict
    state_dict = checkpoint['model_state_dict']
    unexpected_keys = ['audio_model.fc.weight', 'audio_model.fc.bias']
    for key in unexpected_keys:
        if key in state_dict:
            del state_dict[key]

    # Load the modified state dict
    model.load_state_dict(state_dict, strict=False)
    print(f"✅ Loaded model (previous val acc: {checkpoint['val_acc']:.2f}%)")
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-6, weight_decay=1e-5)
    
    best_ffpp_acc = 0
    patience = 3
    patience_counter = 0
    
    print("\n🚀 Starting fine-tuning on FF++...")
    for epoch in range(10):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for frames, mfccs, labels, _ in train_loader:
            frames = frames.to(DEVICE)
            mfccs = mfccs.unsqueeze(1).to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(frames, mfccs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.sigmoid(outputs) > 0.5
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        train_acc = train_correct / train_total * 100 if train_total > 0 else 0
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for frames, mfccs, labels, _ in val_loader:
                frames = frames.to(DEVICE)
                mfccs = mfccs.unsqueeze(1).to(DEVICE)
                labels = labels.float().unsqueeze(1).to(DEVICE)
                
                outputs = model(frames, mfccs)
                preds = torch.sigmoid(outputs) > 0.5
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total * 100 if val_total > 0 else 0
        
        print(f"\n📅 Epoch {epoch+1}/10")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_ffpp_acc:
            best_ffpp_acc = val_acc
            save_path = os.path.join(base_dir, 'best_resnet_ffpp_finetuned.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'previous_val_acc': checkpoint['val_acc']
            }, save_path)
            print(f"  ✅ New best FF++ model saved! ({val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"\n⏹️ Early stopping after {epoch+1} epochs")
            break
    
    print(f"\n🎉 Fine-tuning complete!")
    print(f"Best FF++ validation accuracy: {best_ffpp_acc:.2f}%")
    improvement = best_ffpp_acc - 66.25
    print(f"Improvement: {improvement:+.2f}%")

if __name__ == "__main__":
    main()