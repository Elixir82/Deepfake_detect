import torch
import torch.nn as nn
from torchvision import models

class VideoModel(nn.Module):
    def __init__(self):
        super(VideoModel, self).__init__()

        # Load pretrained ResNet-18
        self.backbone = models.resnet18(pretrained=True)

        # Remove final classification layer
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        features = self.backbone(x)
        return features
