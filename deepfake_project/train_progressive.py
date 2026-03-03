import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset, Subset
from dataset import CombinedDeepfakeDataset
from models.fusion_model import FusionModel
from models.efficientnet_fusion import EfficientNetFusionModel
from models.vit_fusion import ViTFusionModel
import os
import numpy as np
import random
import argparse
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_dataset_splits(datasets_config, val_split=0.2):
    """Create train/val splits that maintain dataset proportions"""
    
    # --- THE FIX: Separate Augmented and Pristine Datasets ---
    print("🔄 Initializing Augmented Training Set...")
    full_train_dataset = CombinedDeepfakeDataset(datasets_config, num_frames=5, is_training=True)
    
    print("🔄 Initializing Pristine Validation Set...")
    full_val_dataset = CombinedDeepfakeDataset(datasets_config, num_frames=5, is_training=False)
    # ---------------------------------------------------------
    
    # Group indices by dataset (we can use either one as a reference since they hold the same files)
    dataset_indices = defaultdict(list)
    for idx, (_, _, _, dataset_name) in enumerate(full_val_dataset.samples):
        dataset_indices[dataset_name].append(idx)
    
    train_indices = []
    val_indices = []
    
    # Split each dataset separately
    for dataset_name, indices in dataset_indices.items():
        n_total = len(indices)
        n_val = int(n_total * val_split)
        
        # Shuffle indices
        random.shuffle(indices)
        
        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])
        
        print(f"  {dataset_name}: {n_total} total, {n_total - n_val} train, {n_val} val")
    
    # Map the training subset to the AUGMENTED dataset, and validation to the PRISTINE dataset
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    
    return train_dataset, val_dataset, full_val_dataset

def train_epoch(model, train_loader, criterion, optimizer, epoch_desc):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (frames, mfccs, labels, datasets) in enumerate(train_loader):
        frames = frames.to(DEVICE)
        mfccs = mfccs.unsqueeze(1).to(DEVICE)
        labels = labels.float().unsqueeze(1).to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(frames, mfccs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate accuracy
        predictions = torch.sigmoid(outputs) > 0.5
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  {epoch_desc} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
    
    return total_loss / len(train_loader), correct / total * 100

def validate(model, val_loader, criterion):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    # Track per-dataset accuracy
    dataset_correct = defaultdict(int)
    dataset_total = defaultdict(int)
    
    with torch.no_grad():
        for frames, mfccs, labels, datasets in val_loader:
            frames = frames.to(DEVICE)
            mfccs = mfccs.unsqueeze(1).to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            
            outputs = model(frames, mfccs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            predictions = torch.sigmoid(outputs) > 0.5
            batch_correct = (predictions == labels).sum().item()
            
            # Track overall
            correct += batch_correct
            total += labels.size(0)
            
            # Track per dataset
            for i, dataset_name in enumerate(datasets):
                if predictions[i] == labels[i]:
                    dataset_correct[dataset_name] += 1
                dataset_total[dataset_name] += 1
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total * 100
    
    return avg_loss, accuracy, dataset_correct, dataset_total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, 
                        choices=['resnet', 'efficientnet', 'vit'],
                        help='Model to train')
    parser.add_argument('--resume', type=str, help='Path to model checkpoint to resume from')
    parser.add_argument('--epochs_per_stage', type=int, default=2, 
                        help='Epochs per progressive stage')
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()
    
    set_seed()
    print(f"🚀 Progressive Training for {args.model}")
    print(f"📱 Using device: {DEVICE}")
    
    # Dataset configurations
    fakeavceleb_config = {
        'name': 'FakeAVCeleb',
        'frames_dir': 'data/frames',
        'audio_dir': 'data/audio_features',
        'labels_path': 'data/labels.csv'
    }
    
    ffpp_config = {
        'name': 'FF++',
        'frames_dir': 'data_ffpp/frames',
        'audio_dir': 'data_ffpp/audio_features',
        'labels_path': 'data_ffpp/labels.csv'
    }
    
    # Stage 1: FakeAVCeleb only
    print("\n" + "="*60)
    print("STAGE 1: Training on FakeAVCeleb only")
    print("="*60)
    
    stage1_config = [fakeavceleb_config]
    train_dataset, val_dataset, _ = get_dataset_splits(stage1_config)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Initialize model
    if args.model == 'resnet':
        model = FusionModel().to(DEVICE)
        save_name = "resnet_progressive"
    elif args.model == 'efficientnet':
        model = EfficientNetFusionModel(pretrained=False).to(DEVICE)
        save_name = "efficientnet_progressive"
    else:  # vit
        model = ViTFusionModel().to(DEVICE)
        save_name = "vit_progressive"
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_acc = 0
    if args.resume and os.path.exists(args.resume):
        print(f"📥 Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_acc = checkpoint.get('val_acc', 0)
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)
    
    # Stage 1 training
    for epoch in range(start_epoch, args.epochs_per_stage):
        print(f"\n📅 Stage 1 - Epoch {epoch+1}/{args.epochs_per_stage}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, 
            f"Stage1 E{epoch+1}"
        )
        
        # Validate
        val_loss, val_acc, dataset_correct, dataset_total = validate(model, val_loader, criterion)
        scheduler.step(val_acc)
        
        print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save if best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'model_type': args.model,
                'stage': 1
            }, f"best_{save_name}_stage1.pth")
            print(f"  ✅ Saved best stage 1 model")
    
    # =================================================================
    # Stage 2: Add FF++ (WITH SELECTIVE LAYER FREEZING)
    # =================================================================
    print("\n" + "="*60)
    print("STAGE 2: Adding FF++ dataset (Fine-tuning with Frozen Layers)")
    print("="*60)
    
    stage2_config = [fakeavceleb_config, ffpp_config]
    train_dataset, val_dataset, _ = get_dataset_splits(stage2_config)
    
    # --- NEW WEIGHTED SAMPLING LOGIC ---
    print("⚖️ Balancing dataset weights for Stage 2...")
    
    dataset_counts = {'FakeAVCeleb': 0, 'FF++': 0}
    for idx in train_dataset.indices:
        dataset_name = train_dataset.dataset.samples[idx][3]
        dataset_counts[dataset_name] += 1
        
    print(f"  Training distribution: {dataset_counts}")
    
    sample_weights = []
    for idx in train_dataset.indices:
        dataset_name = train_dataset.dataset.samples[idx][3]
        weight = 1.0 / dataset_counts[dataset_name]
        sample_weights.append(weight)
        
    sampler_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sampler_weights, 
        num_samples=len(sampler_weights), 
        replacement=True
    )
    
    # THIS is the training loader with the new sampler
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    
    # THIS is the validation loader that got deleted - it needs to be here!
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    # -----------------------------------
    # --- NEW FREEZING LOGIC ---
    print("🧊 Freezing base feature extraction layers...")
    
    total_params = len(list(model.parameters()))
    # Freeze the first 75% of the network. You can adjust this ratio (e.g., 0.7 or 0.8) 
    # depending on how much of the network you want to lock down.
    freeze_until = int(total_params * 0.0) 

    for i, param in enumerate(model.parameters()):
        if i < freeze_until:
            param.requires_grad = False
        else:
            param.requires_grad = True

    # Verify what is actually trainable now
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_elements = sum(p.numel() for p in model.parameters())
    print(f"🔒 Trainable parameters reduced: {trainable_params:,} / {total_elements:,}")
    # --------------------------
    
    # Reset optimizer ONLY for parameters that require gradients
    # This prevents PyTorch from throwing an error about optimizing frozen layers
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=1e-5, 
        weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)
    
    best_acc = 0
    
    for epoch in range(args.epochs_per_stage):
        print(f"\n📅 Stage 2 - Epoch {epoch+1}/{args.epochs_per_stage}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, 
            f"Stage2 E{epoch+1}"
        )
        
        # Validate
        val_loss, val_acc, dataset_correct, dataset_total = validate(model, val_loader, criterion)
        scheduler.step(val_acc)
        
        print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Per-dataset accuracy
        print("\n  Per-dataset validation:")
        for dataset_name in dataset_correct.keys():
            acc = dataset_correct[dataset_name] / dataset_total[dataset_name] * 100
            print(f"    {dataset_name}: {acc:.2f}% ({dataset_correct[dataset_name]}/{dataset_total[dataset_name]})")
        
        # Save if best (NEW FILENAME)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'model_type': args.model,
                'stage': 2,
                'per_dataset_acc': {name: dataset_correct[name]/dataset_total[name]*100 
                                   for name in dataset_correct.keys()}
            }, f"best_{save_name}_stage2_frozen.pth")
            print(f"  ✅ Saved best stage 2 model (Frozen)")
    
    print(f"\n🎉 Progressive training complete for {args.model}!")
    print(f"Best stage 2 accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()