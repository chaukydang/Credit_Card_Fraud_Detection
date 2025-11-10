# src/models/dt_gtan.py
from regex import F
import torch
import torch.nn as nn

from src.models.contrastive import ContrastiveLoss
from src.models.gtan_skeleton import GTANLike
from src.models.temporal_risk import TemporalRiskEmbedding
from src.models.threshold_optimizer import DynamicThreshold

class DT_GTAN(nn.Module):
    """
    Dynamic Threshold GTAN with:
    - Adaptive per-node thresholds
    - Temporal risk decay
    - Contrastive semi-supervised learning
    """
    def __init__(self, in_dim, hid_dim=256, num_heads=4, dropout=0.5):
        super().__init__()
        
        # Base encoder (from GTAN)
        self.gtan_encoder = GTANLike(
            in_dim=in_dim,
            hid_dim=hid_dim,
            heads=num_heads,
            dropout=dropout
        )
        
        # NEW: Dynamic threshold module
        self.threshold_module = DynamicThreshold(hid_dim)
        
        # NEW: Temporal risk with decay
        self.temporal_risk = TemporalRiskEmbedding(
            num_states=3, 
            risk_dim=16, 
            decay_rate=0.1
        )
        
        # NEW: Contrastive learning
        self.contrastive = ContrastiveLoss(temperature=0.5)
        
    def forward(self, g, x, timestamps, labels, train_mask):
        """
        Args:
            g: DGL graph
            x: node features
            timestamps: transaction timestamps
            labels: ground truth labels (0/1/-1)
            train_mask: training mask
        """
        # 1. Get temporal risk features with decay
        current_time = timestamps.max()
        risk_features = self.temporal_risk(labels, timestamps, current_time)
        
        # 2. Concatenate with node features
        x_with_risk = torch.cat([x, risk_features], dim=-1)
        
        # 3. Encode with GTAN
        embeddings = self.gtan_encoder(g, x_with_risk)
        
        # 4. Compute adaptive thresholds
        local_fraud_ratio = self._compute_local_fraud_ratio(g, labels, train_mask)
        node_degree = g.in_degrees().float().unsqueeze(-1)
        thresholds = self.threshold_module(embeddings, local_fraud_ratio, node_degree)
        
        # 5. Prediction
        logits = self.classifier(embeddings)
        probs = torch.sigmoid(logits)
        
        # 6. Apply dynamic thresholds
        predictions = (probs > thresholds).float()
        
        return probs, predictions, embeddings, thresholds
    
    def compute_loss(self, probs, predictions, embeddings, labels, train_mask):
        """Combined loss function"""
        # Standard BCE loss
        bce_loss = F.binary_cross_entropy(probs[train_mask], labels[train_mask].float())
        
        # Contrastive loss for semi-supervised
        contrastive_loss = self.contrastive(embeddings, labels, train_mask)
        
        # Threshold regularization (encourage diversity)
        threshold_reg = self.threshold_module.thresholds.std()
        
        # Total loss
        total_loss = bce_loss + 0.1 * contrastive_loss + 0.01 * threshold_reg
        
        return total_loss, {
            'bce': bce_loss.item(),
            'contrastive': contrastive_loss.item(),
            'threshold_reg': threshold_reg.item()
        }
