import torch
import torch.nn as nn
from models.vit_video import ViTVideo
from models.audio_transformer import AudioTransformer

class ViTFusionModel(nn.Module):
    """Vision Transformer + Audio Transformer Fusion Model"""
    def __init__(self, pretrained=True):
        super().__init__()
        
        # Video branch (ViT)
        self.video_model = ViTVideo(
            image_size=224,
            patch_size=16,
            embed_dim=768,
            num_heads=12,
            num_layers=12,
            num_classes=512  # Output 512-dim features
        )
        
        # Audio branch (Transformer)
        self.audio_model = AudioTransformer(
            input_dim=40,
            d_model=256,
            nhead=8,
            num_layers=4,
            dim_feedforward=1024,
            max_len=160
        )
        
        # Classifier (ViT: 512, AudioTransformer: 128)
        self.classifier = nn.Sequential(
            nn.Linear(512 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, images, mfccs):
        """
        Args:
            images: (batch, num_frames, 3, 224, 224)
            mfccs: (batch, 1, 40, 160)
        """
        batch_size, num_frames, C, H, W = images.shape
        
        # Process all frames through ViT
        images = images.view(batch_size * num_frames, C, H, W)
        video_features = self.video_model(images)  # (batch*num_frames, 512)
        
        # Reshape and average across frames
        video_features = video_features.view(batch_size, num_frames, -1)
        video_features = video_features.mean(dim=1)  # Average pooling across frames
        
        # Get audio features
        audio_features = self.audio_model(mfccs)  # (batch, 128)
        
        # Concatenate
        fused = torch.cat((video_features, audio_features), dim=1)  # (batch, 640)
        
        # Classification
        output = self.classifier(fused)
        
        return output
    
    def get_feature_dims(self):
        return {
            'video': 512,
            'audio': 128,
            'fused': 640
        }