import librosa
import numpy as np
import os
import re

audio_dir = "data/audios"
feature_dir = "data/audio_features"

# Create feature folder
os.makedirs(feature_dir, exist_ok=True)

for audio_file in os.listdir(audio_dir):
    if not audio_file.endswith(".wav"):
        continue

    audio_path = os.path.join(audio_dir, audio_file)
    
    # Clean up the filename (though it should already be clean from extract_audio.py)
    clean_name = re.sub(r'\s+', ' ', os.path.splitext(audio_file)[0]).strip()

    # Load audio
    y, sr = librosa.load(audio_path, sr=16000)

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40
    )

    # Save MFCC as numpy file with cleaned name
    feature_path = os.path.join(feature_dir, clean_name + ".npy")
    np.save(feature_path, mfcc)
    print(f"Extracted MFCC: {clean_name}.npy")