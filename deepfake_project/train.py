import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import DeepfakeDataset
from models.fusion_model import FusionModel
import os
import numpy as np
import random

# ------------------
# Configuration
# ------------------
BATCH_SIZE = 8  # Increased from 4 for more stable training (if GPU memory allows)
EPOCHS = 10  # Increased from 3 for better convergence
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0  # Set to 0 for Windows to avoid multiprocessing issues
PIN_MEMORY = True if DEVICE == "cuda" else False

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()

# ------------------
# Dataset with error handling
# ------------------
print("Loading dataset...")
try:
    dataset = DeepfakeDataset("data")
    print(f"Dataset loaded with {len(dataset)} samples")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

# Split dataset
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

print(f"Training samples: {train_size}, Validation samples: {val_size}")

# Create data loaders with error handling
train_loader = DataLoader(
    train_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    drop_last=True  # Drop last incomplete batch
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

# ------------------
# Model
# ------------------
print("Initializing model...")
model = FusionModel().to(DEVICE)

# Optional: Print model summary
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# ------------------
# Loss & Optimizer
# ------------------
criterion = nn.BCEWithLogitsLoss()

# Add weight decay (L2 regularization) for better generalization
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

# Learning rate scheduler - reduces LR when validation loss plateaus
# Removed 'verbose' parameter for compatibility with older PyTorch
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=2
)

# Gradient clipping to prevent exploding gradients
MAX_GRAD_NORM = 1.0

best_val_acc = 0.0
best_val_loss = float('inf')
patience_counter = 0
EARLY_STOPPING_PATIENCE = 5

# ------------------
# Training Loop
# ------------------
print("\nStarting training...")
for epoch in range(EPOCHS):
    # Training phase
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    for batch_idx, (images, mfccs, labels) in enumerate(train_loader):
        # Move data to device
        images = images.to(DEVICE)
        mfccs = mfccs.unsqueeze(1).to(DEVICE)  # Add channel dimension
        labels = labels.float().unsqueeze(1).to(DEVICE)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images, mfccs)
        loss = criterion(outputs, labels)
        
        # Backward pass with gradient clipping
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        
        # Statistics
        train_loss += loss.item()
        predictions = torch.sigmoid(outputs) > 0.5
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)
        
        # Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
    
    avg_train_loss = train_loss / len(train_loader)
    train_accuracy = train_correct / train_total * 100
    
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
    val_accuracy = val_correct / val_total * 100
    
    # Learning rate scheduling
    scheduler.step(avg_val_loss)
    
    # Print epoch results
    current_lr = optimizer.param_groups[0]['lr']
    print(f"\n{'='*50}")
    print(f"Epoch [{epoch+1}/{EPOCHS}]")
    print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}%")
    print(f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")
    print(f"Learning Rate: {current_lr:.6f}")
    print(f"{'='*50}\n")
    
    # Save best model based on validation accuracy
    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        best_val_loss = avg_val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_accuracy,
            'val_loss': avg_val_loss,
        }, "best_model.pth")
        print(f"✅ New best model saved with Val Acc: {val_accuracy:.2f}%")
        patience_counter = 0
    else:
        patience_counter += 1
        
    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        checkpoint_path = f"checkpoint_epoch_{epoch+1}.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_accuracy,
            'val_loss': avg_val_loss,
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    # Early stopping
    if patience_counter >= EARLY_STOPPING_PATIENCE:
        print(f"Early stopping triggered after {epoch+1} epochs")
        break

print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")