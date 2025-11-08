# src/models/rgat_baseline.py
import torch
import torch.nn as nn
from .layers import GATLayer

class RGATBinary(nn.Module):
    """Relational GAT for binary classification"""
    def __init__(self, in_dim, hid_dim, num_heads=4, num_layers=2, dropout=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(GATLayer(in_dim, hid_dim, num_heads, dropout))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(GATLayer(hid_dim * num_heads, hid_dim, num_heads, dropout))
        
        # Output layer
        self.out = nn.Linear(hid_dim * num_heads, 1)
        self.sigmoid = nn.Sigmoid()
        self.act = nn.ReLU()
    
    def forward(self, g, x):
        h = x
        for layer in self.layers:
            h = self.act(layer(g, h))
        
        logits = self.out(h).squeeze(-1)
        probs = self.sigmoid(logits)
        return probs
