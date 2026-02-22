import cv2
import os
import re

# Folder containing videos
video_dir = "data/videos"

# Folder where frames will be saved
output_dir = "data/frames"

# Create frames folder if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Loop through all video files
for video in os.listdir(video_dir):
    video_path = os.path.join(video_dir, video)

    # Open video file
    cap = cv2.VideoCapture(video_path)

    # Create a clean folder name by replacing multiple spaces with single space
    video_name = os.path.splitext(video)[0]
    # Replace multiple spaces with a single space
    clean_name = re.sub(r'\s+', ' ', video_name).strip()
    frame_folder = os.path.join(output_dir, clean_name)
    os.makedirs(frame_folder, exist_ok=True)

    frame_count = 0

    while True:
        ret, frame = cap.read()

        # ret = False means video ended
        if not ret:
            break

        # Save every 5th frame
        if frame_count % 5 == 0:
            frame_path = os.path.join(frame_folder, f"{frame_count}.jpg")
            cv2.imwrite(frame_path, frame)

        frame_count += 1

    cap.release()