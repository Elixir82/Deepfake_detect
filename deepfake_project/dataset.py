import os
import csv
import torch
import cv2
import numpy as np
import re
from torch.utils.data import Dataset

class CombinedDeepfakeDataset(Dataset):
    def __init__(self, datasets_config, num_frames=5):
        """
        Args:
            datasets_config: List of dictionaries, each containing:
                - 'name': dataset name (for logging)
                - 'videos_dir': path to videos folder
                - 'frames_dir': path to frames folder
                - 'audio_dir': path to audio features folder
                - 'labels_path': path to labels.csv
            num_frames: Number of frames to sample per video
        """
        self.num_frames = num_frames
        self.samples = []  # Each sample: (frames_path, audio_path, label, dataset_name)
        
        # Load each dataset
        for config in datasets_config:
            self._load_dataset(config)
        
        print(f"\n📊 TOTAL SAMPLES LOADED: {len(self.samples)}")
        
        # Print dataset breakdown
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
        
        print(f"\n📂 Loading {dataset_name}...")
        
        # Check if paths exist
        if not os.path.exists(frames_dir):
            print(f"  ⚠️ Frames directory not found: {frames_dir}")
            return
        if not os.path.exists(audio_dir):
            print(f"  ⚠️ Audio directory not found: {audio_dir}")
            return
        if not os.path.exists(labels_path):
            print(f"  ⚠️ Labels file not found: {labels_path}")
            return
        
        # Read CSV
        with open(labels_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header if exists
            
            dataset_samples = 0
            for row in reader:
                if len(row) >= 2:
                    video_name = row[0].strip()
                    label = int(row[1].strip())
                    
                    # Get base name without extension
                    base_name = os.path.splitext(video_name)[0]
                    clean_name = re.sub(r'\s+', ' ', base_name).strip()
                    
                    # Check if frames folder exists
                    frame_folder = os.path.join(frames_dir, clean_name)
                    if not os.path.exists(frame_folder):
                        # Try with original name
                        frame_folder = os.path.join(frames_dir, base_name)
                    
                    if os.path.exists(frame_folder):
                        # Check if audio features exist
                        audio_path = os.path.join(audio_dir, clean_name + ".npy")
                        if not os.path.exists(audio_path):
                            audio_path = os.path.join(audio_dir, base_name + ".npy")
                        
                        if os.path.exists(audio_path):
                            self.samples.append((frame_folder, audio_path, label, dataset_name))
                            dataset_samples += 1
        
        print(f"  ✅ Loaded {dataset_samples} samples from {dataset_name}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame_folder, audio_path, label, dataset_name = self.samples[idx]
        
        # Get all frame files
        frame_files = sorted([f for f in os.listdir(frame_folder) if f.endswith('.jpg')])
        if not frame_files:
            raise FileNotFoundError(f"No frame files found in {frame_folder}")
        
        # Uniform sampling
        total_frames = len(frame_files)
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        
        # Load frames
        frames = []
        for idx in indices:
            frame_path = os.path.join(frame_folder, frame_files[idx])
            image = cv2.imread(frame_path)
            
            if image is None:
                # If frame fails, use black frame
                image = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                image = cv2.resize(image, (224, 224))
            
            # Normalize and convert to tensor
            image = image / 255.0
            image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
            frames.append(image)
        
        # Stack frames: (num_frames, 3, 224, 224)
        frames = torch.stack(frames)
        
        # Load MFCC
        mfcc = np.load(audio_path)
        
        # Pad/truncate MFCC to MAX_LEN
        MAX_LEN = 160
        if mfcc.shape[1] < MAX_LEN:
            pad_width = MAX_LEN - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :MAX_LEN]
        
        mfcc = torch.tensor(mfcc, dtype=torch.float32)
        
        return frames, mfcc, label, dataset_name  # Also return dataset name for analysis