import os
import csv
import torch
import cv2
import numpy as np
import re
from torch.utils.data import Dataset
import albumentations as A

class CombinedDeepfakeDataset(Dataset):
    def __init__(self, datasets_config, num_frames=5, is_training=False):
        """
        Args:
            datasets_config: List of dictionaries with dataset paths.
            num_frames: Number of frames to sample per video.
            is_training: If True, applies intense real-world data augmentation.
        """
        self.num_frames = num_frames
        self.is_training = is_training
        self.samples = [] 
        
        # --- THE REAL-WORLD CORRUPTION PIPELINE ---
        if self.is_training:
            print("🌪️ Data Augmentation ACTIVATED: Training for real-world robustness!")
            self.augmentation = A.Compose([
                # 1. Simulate cheap phone camera sensor grain (The EfficientNet fix!)
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                
                # 2. Simulate shaky hands / poor autofocus
                A.MotionBlur(blur_limit=5, p=0.3),
                
                # 3. Simulate different room lighting (dark bedrooms, bright outdoors)
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
                
                # 4. Look left / look right (Instantly doubles your dataset size visually)
                A.HorizontalFlip(p=0.5),
                
                # 5. Simulate bad social media compression (WhatsApp/TikTok)
                A.ImageCompression(quality_lower=60, quality_upper=90, p=0.4)
            ])
        # ------------------------------------------
        
        # Load each dataset
        for config in datasets_config:
            self._load_dataset(config)
        
        print(f"\n📊 TOTAL SAMPLES LOADED: {len(self.samples)}")
        
        dataset_counts = {}
        for _, _, _, dataset_name in self.samples:
            dataset_counts[dataset_name] = dataset_counts.get(dataset_name, 0) + 1
        
        print("\n📁 Dataset breakdown:")
        for name, count in dataset_counts.items():
            print(f"  {name}: {count} videos")
    
    def _load_dataset(self, config):
        """Load a single dataset"""
        dataset_name = config['name']
        frames_dir = config['frames_dir']
        audio_dir = config['audio_dir']
        labels_path = config['labels_path']
        
        if not os.path.exists(frames_dir) or not os.path.exists(audio_dir) or not os.path.exists(labels_path):
            return
            
        with open(labels_path, 'r') as f:
            reader = csv.reader(f)
            next(reader) 
            
            for row in reader:
                if len(row) >= 2:
                    video_name = row[0].strip()
                    label = int(row[1].strip())
                    
                    base_name = os.path.splitext(video_name)[0]
                    clean_name = re.sub(r'\s+', ' ', base_name).strip()
                    
                    frame_folder = os.path.join(frames_dir, clean_name)
                    if not os.path.exists(frame_folder):
                        frame_folder = os.path.join(frames_dir, base_name)
                    
                    if os.path.exists(frame_folder):
                        audio_path = os.path.join(audio_dir, clean_name + ".npy")
                        if not os.path.exists(audio_path):
                            audio_path = os.path.join(audio_dir, base_name + ".npy")
                        
                        if os.path.exists(audio_path):
                            self.samples.append((frame_folder, audio_path, label, dataset_name))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame_folder, audio_path, label, dataset_name = self.samples[idx]
        
        frame_files = sorted([f for f in os.listdir(frame_folder) if f.endswith('.jpg')])
        if not frame_files:
            raise FileNotFoundError(f"No frame files found in {frame_folder}")
        
        total_frames = len(frame_files)
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        
        frames = []
        for idx in indices:
            frame_path = os.path.join(frame_folder, frame_files[idx])
            image = cv2.imread(frame_path)
            
            if image is None:
                image = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                # --- THE SMURF FIX ---
                # Convert BGR (OpenCV) to RGB (PyTorch/Human reality)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (224, 224))
                
                # Apply Albumentations if training
                if self.is_training:
                    augmented = self.augmentation(image=image)
                    image = augmented['image']
            
            image = image / 255.0
            image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
            frames.append(image)
        
        frames = torch.stack(frames)
        
        # Load MFCC
        mfcc = np.load(audio_path)
        MAX_LEN = 160
        if mfcc.shape[1] < MAX_LEN:
            pad_width = MAX_LEN - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :MAX_LEN]
        
        mfcc = torch.tensor(mfcc, dtype=torch.float32)
        
        return frames, mfcc, label, dataset_name