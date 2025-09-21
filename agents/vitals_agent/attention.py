"""
Multi-head attention mechanism for vital signs temporal analysis
Identifies critical time windows where subtle changes indicate deterioration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism with scaled dot-product attention
    Learns to focus on critical temporal windows in vital sign sequences
    """
    
    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
    ):
        super(MultiHeadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # Optional bias for key and value
        if add_bias_kv:
            self.bias_k = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.bias_v = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.bias_k = self.bias_v = None
        
        self.add_zero_attn = add_zero_attn
        self.dropout_layer = nn.Dropout(dropout)
        
        # Learnable temperature parameter for attention scaling
        self.temperature = nn.Parameter(torch.ones(1))
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters"""
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        
        if self.q_proj.bias is not None:
            nn.init.constant_(self.q_proj.bias, 0.)
            nn.init.constant_(self.k_proj.bias, 0.)
            nn.init.constant_(self.v_proj.bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of multi-head attention
        
        Args:
            query: Query tensor (batch_size, seq_len, embed_dim)
            key: Key tensor (batch_size, seq_len, embed_dim)
            value: Value tensor (batch_size, seq_len, embed_dim)
            mask: Optional mask for padded positions
            need_weights: Whether to return attention weights
            
        Returns:
            Tuple of (attended values, attention weights)
        """
        batch_size, seq_len, embed_dim = query.size()
        
        # Linear projections in batch from embed_dim => h * head_dim
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Transpose for attention calculation: (batch, num_heads, seq_len, head_dim)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Calculate attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1))
        
        # Scale by temperature and sqrt(head_dim)
        attention_scores = attention_scores / (self.temperature * math.sqrt(self.head_dim))
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)  # Add head dimension
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply dropout
        attention_weights = self.dropout_layer(attention_weights)
        
        # Apply attention to values
        attended_values = torch.matmul(attention_weights, V)
        
        # Transpose and reshape back
        attended_values = attended_values.transpose(1, 2).contiguous()
        attended_values = attended_values.view(batch_size, seq_len, embed_dim)
        
        # Final output projection
        output = self.out_proj(attended_values)
        
        if need_weights:
            # Average attention weights across heads for interpretability
            attention_weights_avg = attention_weights.mean(dim=1)
            return output, attention_weights_avg
        
        return output, None


class TemporalAttention(nn.Module):
    """
    Specialized temporal attention for vital signs
    Identifies critical time periods and transitions
    """
    
    def __init__(self, hidden_dim: int = 512, window_sizes: list = [60, 120, 360, 720]):
        super(TemporalAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.window_sizes = window_sizes  # Different time windows in minutes
        
        # Multi-scale temporal convolutions
        self.temporal_convs = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim // len(window_sizes), 
                     kernel_size=w, padding=w//2)
            for w in window_sizes
        ])
        
        # Attention computation
        self.attention_fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Gate for combining multi-scale features
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply temporal attention to identify critical periods
        
        Args:
            x: Input tensor (batch_size, seq_len, hidden_dim)
            
        Returns:
            Tuple of (attended features, attention weights)
        """
        batch_size, seq_len, hidden_dim = x.size()
        
        # Transpose for convolution: (batch, hidden_dim, seq_len)
        x_conv = x.transpose(1, 2)
        
        # Apply multi-scale temporal convolutions
        multi_scale_features = []
        for conv in self.temporal_convs:
            conv_out = conv(x_conv)
            multi_scale_features.append(conv_out)
        
        # Concatenate multi-scale features
        multi_scale = torch.cat(multi_scale_features, dim=1)
        multi_scale = multi_scale.transpose(1, 2)  # Back to (batch, seq_len, hidden_dim)
        
        # Compute attention scores
        attention_scores = self.attention_fc(x)
        attention_weights = F.softmax(attention_scores.squeeze(-1), dim=-1)
        
        # Apply attention
        attended = torch.bmm(attention_weights.unsqueeze(1), x).squeeze(1)
        
        # Gate mechanism to combine original and multi-scale features
        combined = torch.cat([x, multi_scale], dim=-1)
        gate_values = self.gate(combined)
        
        # Gated output
        output = gate_values * x + (1 - gate_values) * multi_scale
        
        return output, attention_weights


class ClinicalAttention(nn.Module):
    """
    Clinically-informed attention mechanism
    Incorporates domain knowledge about vital sign patterns
    """
    
    def __init__(self, input_dim: int = 8, hidden_dim: int = 256):
        super(ClinicalAttention, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Clinical pattern detectors
        self.shock_pattern = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),  # Current + previous values
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.sepsis_pattern = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),  # Current + trends
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Combine clinical patterns with standard attention
        self.pattern_weight = nn.Parameter(torch.tensor(0.3))
    
    def forward(self, x: torch.Tensor, standard_attention: torch.Tensor) -> torch.Tensor:
        """
        Combine clinical patterns with standard attention
        
        Args:
            x: Vital signs sequence (batch, seq_len, input_dim)
            standard_attention: Standard attention weights (batch, seq_len)
            
        Returns:
            Modified attention weights incorporating clinical knowledge
        """
        batch_size, seq_len, _ = x.size()
        
        # Detect shock patterns (BP down, HR up)
        if seq_len > 1:
            current = x[:, 1:, :]
            previous = x[:, :-1, :]
            shock_input = torch.cat([current, previous], dim=-1)
            shock_weights = self.shock_pattern(shock_input).squeeze(-1)
            
            # Pad to match sequence length
            shock_weights = F.pad(shock_weights, (1, 0), value=0)
        else:
            shock_weights = torch.zeros(batch_size, seq_len).to(x.device)
        
        # Detect sepsis patterns (multiple organ dysfunction)
        if seq_len > 2:
            trends = self._compute_trends(x)
            sepsis_input = torch.cat([x, trends], dim=-1)
            sepsis_weights = self.sepsis_pattern(sepsis_input).squeeze(-1)
        else:
            sepsis_weights = torch.zeros(batch_size, seq_len).to(x.device)
        
        # Combine all attention sources
        clinical_attention = (shock_weights + sepsis_weights) / 2
        
        # Weighted combination with standard attention
        combined_attention = (1 - self.pattern_weight) * standard_attention + \
                           self.pattern_weight * clinical_attention
        
        # Renormalize
        combined_attention = F.softmax(combined_attention, dim=-1)
        
        return combined_attention
    
    def _compute_trends(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute short-term trends in vital signs
        
        Args:
            x: Vital signs sequence
            
        Returns:
            Trend features
        """
        if x.size(1) < 3:
            return torch.zeros_like(x)
        
        # Simple differencing for trends
        trends_1 = x[:, 1:, :] - x[:, :-1, :]
        trends_2 = x[:, 2:, :] - x[:, :-2, :]
        
        # Pad to match dimensions
        trends_1 = F.pad(trends_1, (0, 0, 1, 0))
        trends_2 = F.pad(trends_2, (0, 0, 2, 0))
        
        return torch.cat([trends_1, trends_2], dim=-1)


def create_attention_visualizer(attention_weights: torch.Tensor, 
                               timestamps: list,
                               vital_names: list) -> dict:
    """
    Create interpretable visualization data for attention weights
    
    Args:
        attention_weights: Attention weight tensor
        timestamps: List of timestamps
        vital_names: Names of vital signs
        
    Returns:
        Dictionary with visualization data
    """
    weights_np = attention_weights.detach().cpu().numpy()
    
    # Find top attended time points
    top_k = 10
    if len(weights_np.shape) > 1:
        avg_weights = weights_np.mean(axis=0)
    else:
        avg_weights = weights_np
    
    top_indices = avg_weights.argsort()[-top_k:][::-1]
    
    critical_times = [timestamps[i] for i in top_indices if i < len(timestamps)]
    
    return {
        'critical_timepoints': critical_times,
        'attention_scores': avg_weights[top_indices].tolist(),
        'full_attention': avg_weights.tolist(),
        'interpretation': _generate_attention_interpretation(top_indices, avg_weights)
    }


def _generate_attention_interpretation(indices: list, weights: list) -> str:
    """Generate human-readable interpretation of attention patterns"""
    if len(indices) == 0:
        return "No significant patterns detected"
    
    max_weight = weights[indices[0]]
    
    if max_weight > 0.8:
        return "Critical period identified requiring immediate attention"
    elif max_weight > 0.6:
        return "Significant changes detected in vital signs"
    elif max_weight > 0.4:
        return "Moderate variations observed, continued monitoring recommended"
    else:
        return "Stable pattern with distributed attention across time period"