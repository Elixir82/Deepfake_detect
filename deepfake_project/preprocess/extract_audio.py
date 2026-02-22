import os
import subprocess
import re

video_dir = "data/videos"
audio_dir = "data/audios"

# Create audio folder if it doesn't exist
os.makedirs(audio_dir, exist_ok=True)

for video in os.listdir(video_dir):
    video_path = os.path.join(video_dir, video)
    
    # Clean up the filename: replace multiple spaces with single space
    clean_name = re.sub(r'\s+', ' ', os.path.splitext(video)[0]).strip()
    
    # Output audio file name with cleaned name
    audio_name = clean_name + ".wav"
    audio_path = os.path.join(audio_dir, audio_name)

    # FFmpeg command to extract audio
    command = [
        "ffmpeg",
        "-y",               # overwrite if exists
        "-i", video_path,   # input video
        "-ac", "1",         # mono audio
        "-ar", "16000",     # 16kHz sample rate
        audio_path
    ]

    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Extracted audio: {audio_name}")