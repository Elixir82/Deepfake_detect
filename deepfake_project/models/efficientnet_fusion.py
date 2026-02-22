import torch
import torch.nn as nn
from models.efficientnet_video import EfficientNetVideo
from models.audio_lstm import AudioLSTM

class EfficientNetFusionModel(nn.Module):
    def __init__(self, pretrained=True):
        super(EfficientNetFusionModel, self).__init__()
        
        # Video branch (EfficientNet)
        self.video_model = EfficientNetVideo(pretrained=pretrained)
        
        # Audio branch (LSTM)
        self.audio_model = AudioLSTM()
        
        # Classifier (EfficientNet: 1280, LSTM: 128)
        self.classifier = nn.Sequential(
            nn.Linear(1280 + 128, 512),  # Combined features
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize the weights of the classifier layers"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, images, mfcc):
        # images shape: (batch, num_frames, 3, 224, 224)
        batch_size, num_frames, C, H, W = images.shape
    
        # Reshape to process all frames through video model
        images = images.view(batch_size * num_frames, C, H, W)
        video_features = self.video_model(images)  # (batch*num_frames, 512)
    
        # Reshape back and average across frames
        video_features = video_features.view(batch_size, num_frames, -1)
        video_features = video_features.mean(dim=1)  # Average pooling across frames
    
        # Rest of the forward pass (same)
        audio_features = self.audio_model(mfcc)
        fused = torch.cat((video_features, audio_features), dim=1)
        output = self.classifier(fused)
        return output
    
    def get_features(self, image, mfcc):
        """Utility method to get features before classification"""
        video_features = self.video_model(image)
        audio_features = self.audio_model(mfcc)
        fused = torch.cat((video_features, audio_features), dim=1)
        return fused, video_features, audio_features