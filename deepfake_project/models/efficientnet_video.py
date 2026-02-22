import torch
import torch.nn as nn
from torchvision import models

class EfficientNetVideo(nn.Module):
    def __init__(self, pretrained=True):
        super(EfficientNetVideo, self).__init__()
        
        # Load pre-trained EfficientNet-B0
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Remove the classifier
        self.backbone.classifier = nn.Identity()
        
        # Feature dimension is 1280 for EfficientNet-B0
        self.feature_dim = 1280
    
    def forward(self, x):
        # x shape: (batch, 3, 224, 224)
        features = self.backbone(x)
        return features