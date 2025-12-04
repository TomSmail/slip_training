import torch
import torch.nn as nn
from transformers import Wav2Vec2Model
from typing import Optional


class IllnessDetectionModel(nn.Module):
    """
    Wav2Vec2.0-based model for binary illness detection.
    Uses wav2vec2-base as encoder with a classification head on top.
    """
    
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1
    ):
        """
        Args:
            model_name: HuggingFace model identifier for wav2vec2
            hidden_dim: Hidden dimension for classification head
            num_classes: Number of output classes (2 for binary classification)
            dropout: Dropout probability
        """
        super(IllnessDetectionModel, self).__init__()
        
        # Load wav2vec2 encoder
        self.encoder = Wav2Vec2Model.from_pretrained(model_name)
        encoder_dim = self.encoder.config.hidden_size  # 768 for base model
        
        # Classification head: two linear layers with dropout
        self.classifier = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Initialize encoder as frozen
        self.freeze_encoder()
    
    def freeze_encoder(self):
        """Freeze all encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self):
        """Unfreeze all encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = True
    
    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_values: Audio features from Wav2Vec2FeatureExtractor
                         Shape: (batch_size, sequence_length)
        
        Returns:
            Logits for binary classification
            Shape: (batch_size, num_classes)
        """
        # Pass through encoder
        encoder_outputs = self.encoder(input_values)
        
        # Get pooled representation (mean pooling over sequence dimension)
        # encoder_outputs.last_hidden_state shape: (batch_size, seq_len, hidden_dim)
        pooled_output = encoder_outputs.last_hidden_state.mean(dim=1)
        
        # Pass through classification head
        logits = self.classifier(pooled_output)
        
        return logits
    
    def get_classifier_parameters(self):
        """Get parameters of the classification head only."""
        return self.classifier.parameters()
    
    def get_all_parameters(self):
        """Get all model parameters."""
        return self.parameters()

