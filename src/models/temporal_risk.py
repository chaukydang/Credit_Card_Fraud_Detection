# src/models/temporal_risk.py
import torch
import torch.nn as nn

class TemporalRiskEmbedding(nn.Module):
    """Risk embedding with exponential time decay"""
    def __init__(self, num_states=3, risk_dim=16, decay_rate=0.1):
        super().__init__()
        self.risk_emb = nn.Embedding(num_states, risk_dim)
        self.decay_rate = decay_rate
    
    def forward(self, risk_ids, timestamps, current_time):
        """
        Args:
            risk_ids: [N] - risk labels (0/1/2)
            timestamps: [N] - transaction timestamps
            current_time: scalar - current timestamp
        Returns:
            risk_features: [N, risk_dim] with temporal decay
        """
        # Base risk embedding
        base_emb = self.risk_emb(risk_ids)
        
        # Temporal decay weight
        time_diff = current_time - timestamps
        decay_weight = torch.exp(-self.decay_rate * time_diff).unsqueeze(-1)
        
        # Apply decay
        risk_features = base_emb * decay_weight
        return risk_features