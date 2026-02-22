import os
import cv2
import torch
import librosa
import subprocess
import numpy as np

# Import your architectures
from models.fusion_model import FusionModel
from models.efficientnet_fusion import EfficientNetFusionModel
from models.vit_fusion import ViTFusionModel

# --- CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_FRAMES = 5

# Ensure these match the exact filenames of your newly trained models
MODEL_PATHS = {
    "ResNet": "best_resnet_progressive_stage2_frozen.pth",
    "EfficientNet": "best_efficientnet_progressive_stage2_frozen.pth",
    "ViT": "best_vit_progressive_stage2_frozen.pth"
}

# The Ensemble Weights 
WEIGHTS = {
    "ResNet": 0.50,
    "EfficientNet": 0.35,
    "ViT": 0.15
}
# ---------------------

def load_models():
    """Loads all three architectures into memory."""
    print("🧠 Booting up the Ensemble Engine...")
    models = {}
    
    # Load ResNet
    resnet = FusionModel().to(DEVICE)
    resnet.load_state_dict(torch.load(MODEL_PATHS["ResNet"], map_location=DEVICE)["model_state_dict"], strict=False)
    resnet.eval()
    models["ResNet"] = resnet
    
    # Load EfficientNet
    effnet = EfficientNetFusionModel(pretrained=False).to(DEVICE)
    effnet.load_state_dict(torch.load(MODEL_PATHS["EfficientNet"], map_location=DEVICE)["model_state_dict"], strict=False)
    effnet.eval()
    models["EfficientNet"] = effnet
    
    # Load ViT
    vit = ViTFusionModel().to(DEVICE)
    vit.load_state_dict(torch.load(MODEL_PATHS["ViT"], map_location=DEVICE)["model_state_dict"], strict=False)
    vit.eval()
    models["ViT"] = vit
    
    print("✅ All models loaded and ready.")
    return models

def preprocess_video(video_path):
    """
    Extracts 5 evenly spaced frames and the audio MFCCs from the uploaded video.
    Matches dataset.py EXACTLY.
    """
    print(f"🎞️ Processing video: {video_path}")
    
    # ==========================================
    # 1. AUDIO EXTRACTION (FFmpeg + Librosa)
    # ==========================================
    temp_audio_path = "temp_audio.wav"
    
    command = [
        "ffmpeg", "-y", "-i", video_path, 
        "-ac", "1", "-ar", "16000", temp_audio_path
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if os.path.exists(temp_audio_path):
        y, sr = librosa.load(temp_audio_path, sr=16000)
        mfcc_features = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        os.remove(temp_audio_path)
    else:
        mfcc_features = np.zeros((40, 160))
        
    # --- EXACT MATCH: Pad or Truncate to 160 length ---
    MAX_LEN = 160
    if mfcc_features.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - mfcc_features.shape[1]
        mfcc_features = np.pad(mfcc_features, ((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc_features = mfcc_features[:, :MAX_LEN]
        
    mfcc_tensor = torch.tensor(mfcc_features, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # ==========================================
    # 2. FRAME EXTRACTION (OpenCV)
    # ==========================================
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_indices = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
    extracted_frames = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # --- EXACT MATCH to dataset.py ---
            # 1. Resize
            frame_resized = cv2.resize(frame, (224, 224))
            # 2. Normalize by dividing by 255.0 (NO ImageNet normalization!)
            frame_norm = frame_resized / 255.0
            # 3. Convert to tensor and permute to (Channels, Height, Width)
            # Note: We LEAVE it in BGR format, exactly how cv2 loaded it originally.
            frame_tensor = torch.tensor(frame_norm, dtype=torch.float32).permute(2, 0, 1)
            extracted_frames.append(frame_tensor)
            
    cap.release()
    
    frames_tensor = torch.stack(extracted_frames).unsqueeze(0).to(DEVICE)
    
    return frames_tensor, mfcc_tensor

def generate_heatmap(model_name, frames_tensor, video_path):
    """
    Generates the XAI explanation.
    """
    print(f"🔍 Generating XAI Heatmap using {model_name}...")
    heatmap_path = "output_heatmap.jpg"
    
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if ret:
        cv2.putText(frame, f"XAI Heatmap by {model_name} (Coming Soon)", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imwrite(heatmap_path, frame)
    cap.release()
        
    return heatmap_path

def analyze_video(video_path, models):
    """
    The main API function for the Streamlit UI.
    """
    frames, mfccs = preprocess_video(video_path)
    
    with torch.no_grad():
        probs = {
            "ResNet": torch.sigmoid(models["ResNet"](frames, mfccs)).item(),
            "EfficientNet": torch.sigmoid(models["EfficientNet"](frames, mfccs)).item(),
            "ViT": torch.sigmoid(models["ViT"](frames, mfccs)).item()
        }
        
    ensemble_score = (
        (probs["ResNet"] * WEIGHTS["ResNet"]) +
        (probs["EfficientNet"] * WEIGHTS["EfficientNet"]) +
        (probs["ViT"] * WEIGHTS["ViT"])
    )
    
    final_verdict = "FAKE" if ensemble_score >= 0.5 else "REAL"
    
    if final_verdict == "FAKE":
        best_model_name = max(probs, key=probs.get)
    else:
        best_model_name = min(probs, key=probs.get)
        
    heatmap_path = generate_heatmap(best_model_name, frames, video_path)
    
    results = {
        "verdict": final_verdict,
        "ensemble_confidence": ensemble_score if final_verdict == "FAKE" else 1.0 - ensemble_score,
        "individual_scores": probs,
        "explainer_model": best_model_name,
        "heatmap_path": heatmap_path
    }
    
    return results

if __name__ == "__main__":
    my_models = load_models()
    test_results = analyze_video("test_video.mp4", my_models) 
    
    print("\n📊 --- FINAL ENSEMBLE RESULTS ---")
    print(f"Verdict: {test_results['verdict']} ({test_results['ensemble_confidence']*100:.2f}% Confident)")
    for model, score in test_results['individual_scores'].items():
        print(f"{model} Score: {score:.4f}")
    print(f"💡 Explanation routed to: {test_results['explainer_model']}")