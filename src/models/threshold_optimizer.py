# src/models/threshold_optimizer.py
import torch
import torch.nn as nn

class DynamicThreshold(nn.Module):
    """Learn optimal threshold per node"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.threshold_net = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim // 2),  # +2 for local stats
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def forward(self, h, local_fraud_ratio, node_degree):
        """
        Args:
            h: node embeddings [N, D]
            local_fraud_ratio: ratio of fraud in neighbors [N, 1]
            node_degree: node degree (centrality proxy) [N, 1]
        Returns:
            thresholds: per-node threshold [N]
        """
        features = torch.cat([h, local_fraud_ratio, node_degree], dim=-1)
        thresholds = self.threshold_net(features).squeeze(-1)
        return thresholds