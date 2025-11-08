# src/models/gtan_skeleton.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl

class RiskEmbed(nn.Module):
    """Embedding for risk states (fraud/benign/unlabeled)"""
    def __init__(self, num_states=3, dim=16):
        super().__init__()
        self.emb = nn.Embedding(num_states, dim)
    
    def forward(self, risk_ids: torch.Tensor):
        return self.emb(risk_ids)


class TemporalAttention(nn.Module):
    """Temporal attention mechanism for neighbor aggregation"""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
    
    def forward(self, x, mask=None):
        B, N, D = x.shape
        
        # Multi-head attention
        q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        
        # Concatenate heads
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out(out)
        
        return out, attn


class GTANLike(nn.Module):
    """
    GTAN-inspired model: Temporal attention + Risk embedding
    Ready for extension with center-label masking
    """
    def __init__(self, in_dim, hid_dim=256, out_dim=1, heads=4, depth=2, 
                 dropout=0.5, use_risk=True, risk_dim=16, center_masking=True):
        super().__init__()
        self.use_risk = use_risk
        self.center_masking = center_masking
        self.depth = depth
        
        # Risk embedding
        if use_risk:
            self.risk = RiskEmbed(3, risk_dim)
            enc_in_dim = in_dim + risk_dim
        else:
            enc_in_dim = in_dim
        
        # Encoder
        self.drop = nn.Dropout(dropout)
        self.enc_layers = nn.ModuleList()
        
        # First layer
        self.enc_layers.append(nn.Sequential(
            nn.Linear(enc_in_dim, hid_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        ))
        
        # Hidden layers with temporal attention
        self.attn_layers = nn.ModuleList()
        for _ in range(depth - 1):
            self.enc_layers.append(nn.Sequential(
                nn.Linear(hid_dim, hid_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))
            self.attn_layers.append(TemporalAttention(hid_dim, heads))
        
        # Output layer
        self.out = nn.Linear(hid_dim, out_dim)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, g: dgl.DGLGraph, x: torch.Tensor, risk_ids: torch.Tensor = None, 
                train_mask: torch.Tensor = None):
        """
        Args:
            g: DGL graph
            x: node features [N, D]
            risk_ids: risk state IDs [N] (0=benign, 1=fraud, 2=unlabeled)
            train_mask: training mask for center-label masking [N]
        """
        # Add risk embedding
        if self.use_risk and risk_ids is not None:
            r = self.risk(risk_ids)
            x = torch.cat([x, r], dim=-1)
        
        # Center-label masking during training
        if self.center_masking and train_mask is not None and self.training:
            # Mask out center node labels for labeled nodes
            masked_risk_ids = risk_ids.clone()
            masked_risk_ids[train_mask] = 2  # Set to unlabeled
            if self.use_risk:
                r_masked = self.risk(masked_risk_ids)
                x = torch.cat([x[:, :-r.shape[1]], r_masked], dim=-1)
        
        # Encode
        h = x
        for i, layer in enumerate(self.enc_layers):
            h = layer(h)
            
            # Apply temporal attention (skip first layer)
            if i > 0 and i - 1 < len(self.attn_layers):
                # Reshape for attention: [B=1, N, D]
                h_attn = h.unsqueeze(0)
                h_attn, _ = self.attn_layers[i - 1](h_attn)
                h = h + h_attn.squeeze(0)  # Residual connection
        
        # Output
        logits = self.out(h).squeeze(-1)
        probs = self.sigmoid(logits)
        
        return probs