# src/models/rgcn_baseline.py
import torch
import torch.nn as nn
from .layers import RGCNEncoder

class RGCNBinary(nn.Module):
    """RGCN for binary classification (fraud detection)"""
    def __init__(self, in_dim, hid_dim, rel_names, num_layers=2, dropout=0.5):
        super().__init__()
        self.enc = RGCNEncoder(in_dim, hid_dim, 1, rel_names, num_layers, dropout)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, g, x):
        """
        Args:
            g: DGLGraph (heterogeneous or homogeneous)
            x: dict(ntype -> features) or single tensor
        Returns:
            probs: probability of being fraud [0, 1]
        """
        # Handle both hetero and homo graphs
        if isinstance(x, dict):
            h = self.enc(g, x)
            # Get main node type output
            key = list(h.keys())[0]
            logits = h[key].squeeze(-1)
        else:
            # Homogeneous graph - wrap in dict
            ntype = g.ntypes[0] if len(g.ntypes) > 0 else '_N'
            h = self.enc(g, {ntype: x})
            logits = h[ntype].squeeze(-1)
        
        probs = self.sigmoid(logits)
        return probs

