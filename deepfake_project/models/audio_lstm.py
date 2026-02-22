import torch
import torch.nn as nn
import torch.nn.functional as F

class AudioLSTM(nn.Module):
    def __init__(self, input_size=40, hidden_size=128, num_layers=2, dropout=0.3):
        super(AudioLSTM, self).__init__()
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(hidden_size * 2)  # *2 for bidirectional
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Feature dimension
        self.feature_dim = 128
    
    def forward(self, x):
        # x shape: (batch, 1, 40, 160) - [batch, channel, mfcc_coeff, time]
        
        # Remove channel dimension and permute for LSTM
        x = x.squeeze(1)  # (batch, 40, 160)
        x = x.permute(0, 2, 1)  # (batch, time, mfcc_coeff)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Get the last hidden states from both directions
        # hidden shape: (num_layers * 2, batch, hidden_size)
        hidden_forward = hidden[-2, :, :]  # Forward direction last layer
        hidden_backward = hidden[-1, :, :]  # Backward direction last layer
        
        # Concatenate both directions
        combined = torch.cat([hidden_forward, hidden_backward], dim=1)  # (batch, hidden_size * 2)
        
        # Apply layer normalization
        combined = self.layer_norm(combined)
        
        # Final fully connected layers
        features = self.fc(combined)
        
        return features