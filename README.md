<div align="center">
  
# ArtifactNet: Multimodal Deepfake Detection Engine

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> An advanced, asymmetric ensemble routing system that combines visual and auditory cues to robustly detect synthetic media and deepfakes across various digital environments.

</div>

---

## Table of Contents
- [About the Project](#-about-the-project)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)


---

## About the Project

ArtifactNet evaluates potential digital manipulation by jointly analyzing facial artifacts and audio anomalies. Instead of relying on a single monolithic architecture, the engine utilizes **Asymmetric Ensemble Routing**. This allows the system to dynamically shift its trust between different neural network backbones depending on the environmental context of the video (e.g., pristine studio quality vs. highly compressed social media reposts). 

Whether analyzing raw camera footage or heavily compressed WhatsApp forwards, ArtifactNet adapts its detection strategy to maintain high performance and reduce false positives.

---

## Key Features

* **Multimodal Fusion Analysis:** Synchronizes 5-frame visual sequences with 40-coefficient Mel-frequency cepstral coefficients (MFCCs) to detect desynchronization between lip movements and audio tracks.
* **Dynamic Domain Routing:** Adapts ensemble weights on the fly to account for specific real-world artifacts like sensor grain, social media compression, and motion blur.
* **Explainable AI (XAI):** Generates real-time Grad-CAM heatmaps to visually isolate the "Smoking Gun"—highlighting microscopic digital tampering seams or irregular artificial skin textures on the subject's face.
* **Robust Progressive Training:** Utilizes a multi-stage training pipeline leveraging `FakeAVCeleb` and `FaceForensics++ (FF++)` datasets, reinforced with heavy `Albumentations` corruption pipelines for real-world resilience.

---

## Tech Stack

**Core Machine Learning & Deep Learning**
* **PyTorch / Torchvision:** Core framework for model building and training.
* **Facenet-PyTorch (MTCNN):** For highly accurate, frame-by-frame face detection and cropping.
* **Grad-CAM:** For Explainable AI visual heatmaps.

**Audio Processing**
* **Librosa:** For extracting Mel-frequency cepstral coefficients (MFCCs).
* **FFmpeg:** Backend dependency for stripping and processing audio from `.mp4` files.

**Data Augmentation & Computer Vision**
* **OpenCV:** Video frame extraction and image processing.
* **Albumentations:** Advanced image augmentation to simulate real-world video degradation.

**Frontend & Data Visualization**
* **Streamlit:** For building the interactive, web-based user dashboard.
* **Pandas / Matplotlib / Seaborn:** For data tracking, ROC curves, and confusion matrix generation.

---

## System Architecture

The ensemble engine integrates three distinct multimodal network branches:

1.  **ResNet Fusion (`FusionModel`):** Pairs a ResNet-18 visual backbone with a custom CNN for audio processing. Highly effective for standard detection but sensitive to raw camera grain.
2.  **EfficientNet Fusion (`EfficientNetFusionModel`):** Pairs EfficientNet-B0 with a Bidirectional LSTM (`AudioLSTM`). Exceptionally resilient to heavy social media compression.
3.  **Vision Transformer Fusion (`ViTFusionModel`):** Pairs a pure Vision Transformer (ViT) with an Audio Transformer for deep, patch-based self-attention analysis.

### Dynamic Weighting Mathematics

The final classification verdict is derived using a dynamically weighted sum of the sigmoid probabilities from each model:

$$S_{final} = (P_{ResNet} \cdot w_{res}) + (P_{EfficientNet} \cdot w_{eff}) + (P_{ViT} \cdot w_{vit})$$

The weights ($w$) are dynamically routed based on the selected environmental context:
* **Direct Mobile Camera:** Trusts ResNet heavily, minimizing EfficientNet's sensitivity to raw sensor grain.
* **Social Media Repost:** Reverses trust, relying on EfficientNet to pierce through severe algorithmic compression.
* **Standard/High-Quality:** Utilizes a balanced distribution across all three models.

---

## Project Structure

```text
Deepfake_detect/
├── app.py                            # Streamlit web interface and routing logic
├── ensemble_engine.py                # Core MTCNN tracking, MFCC extraction, and XAI
├── dataset.py                        # Dataset loader with Albumentations pipeline
├── inference.py                      # Single-video CLI inference script
├── compare_models.py                 # Evaluation script (ROC/Confusion Matrices)
├── models/                           # Neural Network Architectures
│   ├── audio_lstm.py                 
│   ├── audio_model.py                
│   ├── audio_transformer.py          
│   ├── efficientnet_fusion.py        
│   ├── fusion_model.py               
│   └── vit_fusion.py                 
├── preprocess/                       # FFmpeg and Librosa extraction scripts
│   ├── audio_features.py             
│   ├── extract_audio.py              
│   └── extract_frames.py             
└── train_scripts/                    
    ├── train.py                      # Standard training loop
    ├── train_progressive.py          # Progressive training with layer freezing
    └── ffpp_finetune/                # Domain-specific fine-tuning scripts
