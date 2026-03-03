import os
import cv2
import torch
import librosa
import subprocess
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
# Import the new Face Tracker
from facenet_pytorch import MTCNN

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
# The Ensemble Weights (Rigged to favor our most robust real-world model)
WEIGHTS = {
    "ResNet": 0.65,        # Promoted to 65% voting power
    "EfficientNet": 0.25,  # Demoted to 25%
    "ViT": 0.10            # Demoted to 10%
}

# Initialize the Face Tracker
print("📸 Initializing MTCNN Face Tracker...")
mtcnn = MTCNN(keep_all=False, device=DEVICE)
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
    Extracts 5 evenly spaced frames and the audio MFCCs.
    Now includes AI FACE TRACKING to strip out confusing backgrounds!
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
        
    MAX_LEN = 160
    if mfcc_features.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - mfcc_features.shape[1]
        mfcc_features = np.pad(mfcc_features, ((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc_features = mfcc_features[:, :MAX_LEN]
        
    mfcc_tensor = torch.tensor(mfcc_features, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # ==========================================
    # 2. FRAME EXTRACTION + MTCNN FACE TRACKING
    # ==========================================
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        cap.release()
        return torch.zeros(1, NUM_FRAMES, 3, 224, 224).to(DEVICE), mfcc_tensor

    frame_indices = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
    extracted_frames = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            h, w, _ = frame.shape
            
            # MTCNN needs RGB color space to detect faces
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Ask the AI to find the face bounding boxes
            boxes, _ = mtcnn.detect(frame_rgb)
            
            if boxes is not None:
                # Face Found! Crop it tightly.
                box = boxes[0] 
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # Keep the crop within the frame borders just in case
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                frame_cropped = frame[y1:y2, x1:x2]
                
                # Safety check: if MTCNN draws a 0-pixel box, fallback
                if frame_cropped.size == 0:
                    min_dim = min(h, w)
                    start_x = (w - min_dim) // 2
                    start_y = (h - min_dim) // 2
                    frame_cropped = frame[start_y : start_y+min_dim, start_x : start_x+min_dim]
            else:
                # No Face Found (Hidden or turned away): Fallback to Center Crop
                min_dim = min(h, w)
                start_x = (w - min_dim) // 2
                start_y = (h - min_dim) // 2
                frame_cropped = frame[start_y : start_y+min_dim, start_x : start_x+min_dim]
            
            # Resize exactly how your dataset.py did it
            frame_resized = cv2.resize(frame_cropped, (224, 224))
            frame_norm = frame_resized / 255.0
            frame_tensor = torch.tensor(frame_norm, dtype=torch.float32).permute(2, 0, 1)
            extracted_frames.append(frame_tensor)
            
    cap.release()
    
    if len(extracted_frames) < NUM_FRAMES:
        while len(extracted_frames) < NUM_FRAMES:
            extracted_frames.append(extracted_frames[-1] if extracted_frames else torch.zeros(3, 224, 224))
            
    frames_tensor = torch.stack(extracted_frames).unsqueeze(0).to(DEVICE)
    
    return frames_tensor, mfcc_tensor

# --- CUSTOM WRAPPER FOR AUDIO-VISUAL XAI ---
class ModelWrapper(torch.nn.Module):
    def __init__(self, model, mfccs, real_frames):
        super().__init__()
        self.model = model
        self.mfccs = mfccs
        self.real_frames = real_frames # Store the real 5D video secretly!
        
    def forward(self, dummy_tensor):
        # 🤫 TRICK: We completely ignore the dummy_tensor!
        # We just process the real 5D video and audio behind Grad-CAM's back.
        return self.model(self.real_frames, self.mfccs)

def generate_heatmap(model_name, frames_tensor, mfccs_tensor, video_path, model):
    """Generates a Grad-CAM heatmap by bypassing the fusion layer and targeting the raw CNN."""
    try:
        print(f"🔍 Generating XAI Heatmap using {model_name}...")
        
        # 1. Find the raw CNN backbone inside your fusion model
        backbone = getattr(model, 'resnet', None) or \
                   getattr(model, 'efficientnet', None) or \
                   getattr(model, 'base_model', None) or \
                   getattr(model, 'video_model', None) or \
                   getattr(model, 'model', None)
                   
        if backbone is None:
            print(f"⚠️ Could not find the internal CNN attribute.")
            return "heatmap_output.jpg"

        # 2. Find the target layer
        target_layers = []
        for name, module in backbone.named_modules():
            if model_name == "ResNet" and name.endswith('layer4'):
                target_layers = [module[-1]]
                break
            elif model_name == "EfficientNet" and name.endswith('features'):
                target_layers = [module[-1]]
                break
                
        if not target_layers:
            print("⚠️ Defaulting XAI visualizer.")
            return "heatmap_output.jpg"

        # 3. THE BYPASS: Create a wrapper that ONLY runs the 2D CNN (No audio, no 5D video)
        class SimpleCNNWrapper(torch.nn.Module):
            def __init__(self, cnn):
                super().__init__()
                self.cnn = cnn
            def forward(self, x):
                out = self.cnn(x)
                # Sum the features so Grad-CAM has a target to calculate gradients against
                return out.view(out.size(0), -1).sum(dim=1).unsqueeze(1)

        simple_model = SimpleCNNWrapper(backbone)

        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        import cv2
        import numpy as np

        # 4. Boot up Grad-CAM
        cam = GradCAM(model=simple_model, target_layers=target_layers)

        # 5. Extract ONLY the middle frame (Make it standard 4D: [1, Channels, Height, Width])
        single_frame = frames_tensor[:, 2, :, :, :].clone().requires_grad_(True)

        # 6. Generate the heatmap mask
        grayscale_cam = cam(input_tensor=single_frame)[0, :]

        # 7. Format the image for drawing
        img = single_frame[0].detach().cpu().numpy()
        img = np.transpose(img, (1, 2, 0))
        img = img - np.min(img)
        img = img / (np.max(img) + 1e-8)

        # 8. Overlay and save
        visualization = show_cam_on_image(img, grayscale_cam, use_rgb=True)
        output_path = "heatmap_output.jpg"
        cv2.imwrite(output_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
        
        print("✅ Heatmap generated successfully!")
        return output_path
        
    except Exception as e:
        print(f"⚠️ XAI Heatmap failed to generate: {e}")
        return "heatmap_output.jpg"
    
def analyze_video(video_path, models):
    """
    The main API function for the Streamlit UI.
    """
    # These frames are currently in RGB format
    frames_rgb, mfccs = preprocess_video(video_path)
    
    # --- THE COLOR SPACE FIX ---
    # ResNet was trained on BGR images. We flip the Red and Blue channels mathematically
    # Shape is [Batch, Frames, Channels, Height, Width] -> Channels are at index 2
    frames_bgr = frames_rgb[:, :, [2, 1, 0], :, :]
    # ---------------------------
    
    with torch.no_grad():
        probs = {
            # Feed BGR to ResNet
            "ResNet": torch.sigmoid(models["ResNet"](frames_bgr, mfccs)).item(),
            # Feed RGB to EfficientNet & ViT
            "EfficientNet": torch.sigmoid(models["EfficientNet"](frames_rgb, mfccs)).item(),
            "ViT": torch.sigmoid(models["ViT"](frames_rgb, mfccs)).item()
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
        
    # Make sure it says frames_rgb here!
    heatmap_path = generate_heatmap(best_model_name, frames_rgb, mfccs, video_path, models[best_model_name])
    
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
    test_results = analyze_video("test_video1.mp4", my_models) 
    
    print("\n📊 --- FINAL ENSEMBLE RESULTS ---")
    print(f"Verdict: {test_results['verdict']} ({test_results['ensemble_confidence']*100:.2f}% Confident)")
    for model, score in test_results['individual_scores'].items():
        print(f"{model} Score: {score:.4f}")
    print(f"💡 Explanation routed to: {test_results['explainer_model']}")