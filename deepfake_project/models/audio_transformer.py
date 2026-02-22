import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """Positional encoding for audio transformer"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1), :]

class AudioTransformer(nn.Module):
    """Transformer for audio MFCC features"""
    def __init__(
        self,
        input_dim=40,
        d_model=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        max_len=160
    ):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128)  # Final audio features
        )
        
        # Pooling: use mean of all timesteps
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x):
        # x: (batch, 1, 40, 160) - [batch, channel, mfcc, time]
        x = x.squeeze(1)  # (batch, 40, 160)
        x = x.permute(0, 2, 1)  # (batch, time, mfcc)
        
        # Project to d_model
        x = self.input_proj(x)  # (batch, time, d_model)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer
        x = self.transformer(x)  # (batch, time, d_model)
        
        # Pool across time dimension
        x = x.permute(0, 2, 1)  # (batch, d_model, time)
        x = self.pool(x).squeeze(-1)  # (batch, d_model)
        
        # Project to final features
        features = self.output_proj(x)  # (batch, 128)
        
        return features
    
    def get_feature_dim(self):
        return 128