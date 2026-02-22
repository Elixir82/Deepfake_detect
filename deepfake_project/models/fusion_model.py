import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class VideoModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Using weights='DEFAULT' fixes the deprecation warning you saw!
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # 🛠️ THE FIX FOR VIDEO: Instead of unpacking the layers and losing their names,
        # we keep the original ResNet structure and just swap the final classification 
        # layer with an "Identity" (do-nothing) layer. This outputs the correct (B, 512) shape!
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        return self.backbone(x)   # (B, 512)

class AudioModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 🛠️ THE FIX FOR AUDIO: Reverting to the exact variable names used during training
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        
        # Our stabilizing fix
        self.adaptive_pool = nn.AdaptiveAvgPool2d((10, 10))

        # 🔑 IMPORTANT: matches checkpoint
        self.fc = nn.Linear(64 * 10 * 10, 256)

    def forward(self, x):
        # We apply the ReLUs and MaxPools functionally here to keep the architecture clean
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        
        x = self.adaptive_pool(x)     # (B, 64, 10, 10) - Guaranteed!
        x = x.view(x.size(0), -1)     # (B, 6400)
        return self.fc(x)             # (B, 256)

class FusionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.video_model = VideoModel()
        self.audio_model = AudioModel()

        self.classifier = nn.Sequential(
            nn.Linear(512 + 256, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, images, mfcc):
        # 🛡️ STRICT VALIDATION
        assert images.dim() == 5, f"FATAL: Expected images to be 5D (B, T, C, H, W), got {images.dim()}D."
        assert mfcc.dim() == 4, f"FATAL: Expected mfcc to be 4D (B, C, H, W), got {mfcc.dim()}D."
        
        B, T, C, H, W = images.shape
        assert T > 0, "FATAL: Video frame sequence length (T) cannot be 0."

        video_feats = []
        for t in range(T):
            video_feats.append(self.video_model(images[:, t]))

        video_features = torch.stack(video_feats, dim=1).mean(dim=1)
        audio_features = self.audio_model(mfcc)

        fused = torch.cat([video_features, audio_features], dim=1)
        return self.classifier(fused)