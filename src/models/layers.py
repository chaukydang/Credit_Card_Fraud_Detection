# src/models/layers.py
import torch
import torch.nn as nn
import dgl
import dgl.nn as dglnn

class RGCNEncoder(nn.Module):
    """Relational Graph Convolutional Network Encoder"""
    def __init__(self, in_dim, hid_dim, out_dim, rel_names, num_layers=2, dropout=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        self.num_layers = num_layers
        
        # First layer
        self.layers.append(
            dglnn.HeteroGraphConv({
                r: dglnn.GraphConv(in_dim, hid_dim, norm='both', weight=True, bias=True) 
                for r in rel_names
            }, aggregate='sum')
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(
                dglnn.HeteroGraphConv({
                    r: dglnn.GraphConv(hid_dim, hid_dim, norm='both', weight=True, bias=True)
                    for r in rel_names
                }, aggregate='sum')
            )
        
        # Output layer
        self.layers.append(
            dglnn.HeteroGraphConv({
                r: dglnn.GraphConv(hid_dim, out_dim, norm='both', weight=True, bias=True)
                for r in rel_names
            }, aggregate='sum')
        )
        
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
    
    def forward(self, g, h_dict):
        for i, layer in enumerate(self.layers):
            h_dict = layer(g, h_dict)
            if i != len(self.layers) - 1:  # Not last layer
                h_dict = {k: self.drop(self.act(v)) for k, v in h_dict.items()}
        return h_dict


class GATLayer(nn.Module):
    """Graph Attention Layer"""
    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.5):
        super().__init__()
        self.gat = dglnn.GATConv(in_dim, out_dim, num_heads=num_heads, 
                                  feat_drop=dropout, attn_drop=dropout)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, g, h):
        h = self.gat(g, h)
        h = h.flatten(1)  # Flatten multi-head outputs
        return self.dropout(h)
