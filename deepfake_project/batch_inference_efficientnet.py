import os
import csv
import torch
from torch.utils.data import DataLoader

from dataset import CombinedDeepfakeDataset
from models.efficientnet_fusion import EfficientNetFusionModel


# ---------------- CONFIG ----------------
BATCH_SIZE = 1
NUM_FRAMES = 5
# Updated to point to your newly trained Stage 2 frozen model
MODEL_PATH = "best_efficientnet_progressive_stage2_frozen.pth"
OUTPUT_CSV = "batch_results_efficientnet.csv"

FAKE_TH = 0.8
REAL_TH = 0.2
# ----------------------------------------


def decide_label(prob):
    if prob >= FAKE_TH:
        return "FAKE", prob
    elif prob <= REAL_TH:
        return "REAL", 1.0 - prob
    else:
        return "UNCERTAIN", abs(prob - 0.5) * 2


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("📦 Loading dataset...")

    # Updated to correctly load and label both datasets
    datasets_config = [
        {
            "name": "FakeAVCeleb",
            "frames_dir": "data/frames",
            "audio_dir": "data/audio_features",
            "labels_path": "data/labels.csv",
        },
        {
            "name": "FF++",
            "frames_dir": "data_ffpp/frames",
            "audio_dir": "data_ffpp/audio_features",
            "labels_path": "data_ffpp/labels.csv",
        }
    ] 

    dataset = CombinedDeepfakeDataset(
        datasets_config=datasets_config,
        num_frames=NUM_FRAMES
    )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("🧠 Loading EfficientNet fusion model...")
    model = EfficientNetFusionModel(pretrained=False).to(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    model.eval()

    print("✍️ Writing results to CSV...")
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        # Updated headers to match what the compare_models.py script expects
        writer.writerow([
            "id",
            "dataset",
            "true_label",
            "probability",
            "pred_class",
            "confidence"
        ])

        with torch.no_grad():
            for i, (frames, mfcc, label, dataset_name) in enumerate(loader):
                frames = frames.to(device)
                mfcc = mfcc.unsqueeze(1).to(device)

                logits = model(frames, mfcc)
                prob = torch.sigmoid(logits).item()

                pred_label, confidence = decide_label(prob)

                writer.writerow([
                    i,
                    dataset_name[0], # Extracts "FakeAVCeleb" or "FF++" dynamically
                    label.item(),
                    f"{prob:.4f}",
                    pred_label,
                    f"{confidence:.4f}"
                ])

                if i % 50 == 0:
                    print(f"Processed {i} videos")

    print("✅ Batch inference completed")
    print(f"📄 Saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()