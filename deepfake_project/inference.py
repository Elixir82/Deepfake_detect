import os
import re
import cv2
import torch
import numpy as np

from models.fusion_model import FusionModel

# ------------------
# CONFIG
# ------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "best_resnet_progressive_stage2.pth"
VIDEO_NAME = "FVA_ (125).mp4"

NUM_FRAMES = 5
IMG_SIZE = 224
MAX_MFCC_LEN = 160

# ------------------
# Load model
# ------------------
print(f"Loading model from {MODEL_PATH}...")
model = FusionModel().to(DEVICE)

# Dummy forward to initialize lazy layers
dummy_frames = torch.randn(1, NUM_FRAMES, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
dummy_mfcc = torch.randn(1, 1, 40, MAX_MFCC_LEN).to(DEVICE)
_ = model(dummy_frames, dummy_mfcc)

# Load trained weights
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()
print("Model loaded successfully!")

# ------------------
# Clean video name
# ------------------
base_name = os.path.splitext(VIDEO_NAME)[0]
clean_name = re.sub(r"\s+", " ", base_name).strip()

# ------------------
# Load FRAMES
# ------------------
frame_folder = os.path.join("data/frames", clean_name)
if not os.path.exists(frame_folder):
    raise FileNotFoundError(f"Frame folder not found: {frame_folder}")

frame_files = sorted([f for f in os.listdir(frame_folder) if f.endswith(".jpg")])
if len(frame_files) == 0:
    raise FileNotFoundError("No frame images found")

indices = np.linspace(0, len(frame_files) - 1, NUM_FRAMES, dtype=int)

frames = []
for idx in indices:
    frame_path = os.path.join(frame_folder, frame_files[idx])
    img = cv2.imread(frame_path)

    if img is None:
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    else:
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    frames.append(img)

frames = torch.stack(frames)              # (5, 3, 224, 224)
frames = frames.unsqueeze(0).to(DEVICE)   # (1, 5, 3, 224, 224)

# ------------------
# Load MFCC
# ------------------
mfcc_path = os.path.join("data/audio_features", clean_name + ".npy")
if not os.path.exists(mfcc_path):
    raise FileNotFoundError(f"MFCC file not found: {mfcc_path}")

mfcc = np.load(mfcc_path)

if mfcc.shape[1] < MAX_MFCC_LEN:
    pad = MAX_MFCC_LEN - mfcc.shape[1]
    mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="constant")
else:
    mfcc = mfcc[:, :MAX_MFCC_LEN]

mfcc = torch.tensor(mfcc, dtype=torch.float32)
mfcc = mfcc.unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, 40, 160)

# ------------------
# Inference
# ------------------
print("\nRunning inference on 5-frame clip...")

with torch.no_grad():
    output = model(frames, mfcc)
    prob = torch.sigmoid(output).item()

label = "FAKE" if prob > 0.5 else "REAL"
confidence = prob if prob > 0.5 else 1 - prob

# ------------------
# Result
# ------------------
print("\n" + "=" * 60)
print(f"Video: {VIDEO_NAME}")
print(f"Probability: {prob:.4f}")
print(f"Prediction: {label}")
print(f"Confidence: {confidence:.4f}")
print("=" * 60)

if label == "FAKE":
    print("⚠️  This video appears to be a DEEPFAKE")
else:
    print("✅ This video appears to be REAL")