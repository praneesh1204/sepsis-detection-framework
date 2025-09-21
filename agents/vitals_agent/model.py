"""
Bidirectional LSTM implementation for Vital Signs Agent
Processes 24-hour windows of physiological data for sepsis detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class VitalsConfig:
    """Configuration for Vital Signs LSTM model"""
    input_dim: int = 8  # HR, BP_sys, BP_dia, RR, Temp, SpO2, MAP, Shock_Index
    hidden_dim: int = 256
    num_layers: int = 3
    dropout: float = 0.3
    bidirectional: bool = True
    sequence_length: int = 1440  # 24 hours at 1-minute intervals
    attention_heads: int = 8
    output_dim: int = 1  # Sepsis risk score


class BiLSTMVitalsModel(nn.Module):
    """
    Bidirectional LSTM with attention mechanism for vital signs analysis
    Detects subtle patterns in physiological data that indicate early sepsis
    """
    
    def __init__(self, config: VitalsConfig):
        super(BiLSTMVitalsModel, self).__init__()
        self.config = config
        
        # Input normalization layer
        self.input_norm = nn.LayerNorm(config.input_dim)
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=config.bidirectional
        )
        
        # Calculate LSTM output dimension
        lstm_output_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        
        # Attention layer (imported from attention.py)
        from .attention import MultiHeadAttention
        self.attention = MultiHeadAttention(
            embed_dim=lstm_output_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout
        )
        
        # Feature extraction layers
        self.feature_layers = nn.Sequential(
            nn.Linear(lstm_output_dim, 512),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Output layer for sepsis risk
        self.output_layer = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, config.output_dim),
            nn.Sigmoid()
        )
        
        # Auxiliary outputs for interpretability
        self.trend_detector = nn.Linear(lstm_output_dim, 4)  # Stable, Improving, Deteriorating, Critical
        self.shock_detector = nn.Linear(lstm_output_dim, 1)  # Shock probability
        
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            mask: Optional mask for padded sequences
            
        Returns:
            Dictionary containing:
                - risk_score: Sepsis risk probability
                - attention_weights: Attention over time steps
                - trend: Patient trend classification
                - shock_risk: Probability of shock
                - hidden_states: LSTM hidden states for interpretability
        """
        batch_size = x.size(0)
        
        # Normalize inputs
        x = self.input_norm(x)
        
        # Pass through LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention mechanism
        attended_out, attention_weights = self.attention(
            lstm_out, lstm_out, lstm_out, mask=mask
        )
        
        # Global pooling strategies
        # Max pooling to capture critical events
        max_pooled = torch.max(attended_out, dim=1)[0]
        # Mean pooling for overall status
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(attended_out)
            mean_pooled = (attended_out * mask_expanded).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        else:
            mean_pooled = torch.mean(attended_out, dim=1)
        
        # Combine pooling strategies
        combined_features = max_pooled + mean_pooled
        
        # Extract features
        features = self.feature_layers(combined_features)
        
        # Generate outputs
        risk_score = self.output_layer(features)
        trend = F.softmax(self.trend_detector(combined_features), dim=-1)
        shock_risk = torch.sigmoid(self.shock_detector(combined_features))
        
        return {
            'risk_score': risk_score,
            'attention_weights': attention_weights,
            'trend': trend,
            'shock_risk': shock_risk,
            'hidden_states': lstm_out,
            'features': features
        }
    
    def detect_compensatory_shock(
        self, 
        vitals_sequence: torch.Tensor
    ) -> Tuple[float, str]:
        """
        Specialized method to detect compensatory shock patterns
        Example: BP declining from 135/85 to 118/76 while HR increases 72->88
        
        Args:
            vitals_sequence: Time series of vital signs
            
        Returns:
            Tuple of (probability, explanation)
        """
        with torch.no_grad():
            output = self.forward(vitals_sequence.unsqueeze(0))
            shock_prob = output['shock_risk'].item()
            
            # Analyze patterns
            bp_trend = self._analyze_blood_pressure_trend(vitals_sequence)
            hr_trend = self._analyze_heart_rate_trend(vitals_sequence)
            
            explanation = ""
            if bp_trend < -0.1 and hr_trend > 0.1:
                explanation = "Compensatory pattern detected: BP declining while HR increasing"
            elif shock_prob > 0.7:
                explanation = "High shock risk based on vital sign patterns"
            
            return shock_prob, explanation
    
    def _analyze_blood_pressure_trend(self, vitals: torch.Tensor) -> float:
        """Analyze blood pressure trend over time"""
        # Extract MAP (Mean Arterial Pressure) - index 6
        map_values = vitals[:, 6].cpu().numpy()
        # Calculate trend using linear regression
        x = np.arange(len(map_values))
        if len(map_values) > 1:
            trend = np.polyfit(x, map_values, 1)[0]
            return trend
        return 0.0
    
    def _analyze_heart_rate_trend(self, vitals: torch.Tensor) -> float:
        """Analyze heart rate trend over time"""
        # Extract HR - index 0
        hr_values = vitals[:, 0].cpu().numpy()
        x = np.arange(len(hr_values))
        if len(hr_values) > 1:
            trend = np.polyfit(x, hr_values, 1)[0]
            return trend
        return 0.0
    
    def get_interpretable_features(
        self, 
        x: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Extract interpretable features for clinical understanding
        
        Returns:
            Dictionary of interpretable features and their values
        """
        with torch.no_grad():
            output = self.forward(x)
            
            # Extract attention peaks (most important time points)
            attention = output['attention_weights'].squeeze().cpu().numpy()
            top_attention_idx = np.argsort(attention.mean(axis=0))[-10:]
            
            # Get trend probabilities
            trends = output['trend'].cpu().numpy()
            trend_labels = ['Stable', 'Improving', 'Deteriorating', 'Critical']
            trend_probs = {label: prob for label, prob in zip(trend_labels, trends[0])}
            
            return {
                'risk_score': output['risk_score'].item(),
                'shock_risk': output['shock_risk'].item(),
                'critical_timepoints': top_attention_idx.tolist(),
                'trend_analysis': trend_probs,
                'attention_distribution': attention
            }


class VitalsEnsemble(nn.Module):
    """
    Ensemble of multiple BiLSTM models for robust predictions
    Helps reduce overfitting and improves generalization
    """
    
    def __init__(self, num_models: int = 3, config: Optional[VitalsConfig] = None):
        super(VitalsEnsemble, self).__init__()
        self.config = config or VitalsConfig()
        
        # Create ensemble of models with different initializations
        self.models = nn.ModuleList([
            BiLSTMVitalsModel(self.config) for _ in range(num_models)
        ])
        
        # Ensemble combination layer
        self.ensemble_combiner = nn.Sequential(
            nn.Linear(num_models, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ensemble
        
        Returns aggregated predictions from all models
        """
        all_predictions = []
        all_attention = []
        
        for model in self.models:
            output = model(x, mask)
            all_predictions.append(output['risk_score'])
            all_attention.append(output['attention_weights'])
        
        # Stack predictions
        predictions_stack = torch.stack(all_predictions, dim=-1)
        
        # Weighted average (learned)
        ensemble_risk = self.ensemble_combiner(predictions_stack).squeeze(-1)
        
        # Average attention weights
        avg_attention = torch.stack(all_attention).mean(dim=0)
        
        return {
            'risk_score': ensemble_risk,
            'individual_predictions': predictions_stack,
            'attention_weights': avg_attention,
            'uncertainty': predictions_stack.std(dim=-1)
        }


def create_vitals_model(
    pretrained_path: Optional[str] = None,
    config: Optional[VitalsConfig] = None
) -> BiLSTMVitalsModel:
    """
    Factory function to create and optionally load a pretrained vitals model
    
    Args:
        pretrained_path: Path to pretrained model weights
        config: Model configuration
        
    Returns:
        Initialized BiLSTMVitalsModel
    """
    config = config or VitalsConfig()
    model = BiLSTMVitalsModel(config)
    
    if pretrained_path:
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded pretrained model from {pretrained_path}")
    
    return model