# src/models/contrastive.py
from regex import F
import torch
import torch.nn as nn

class ContrastiveLoss(nn.Module):
    """Contrastive loss for semi-supervised learning"""
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, embeddings, labels, mask):
        """
        Args:
            embeddings: [N, D]
            labels: [N] - ground truth (0/1/-1 for unlabeled)
            mask: [N] - labeled nodes mask
        """
        # Normalize embeddings
        embeddings = F.normalize(embeddings, dim=1)
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature
        
        # Create positive/negative masks
        label_matrix = labels.unsqueeze(1) == labels.unsqueeze(0)
        positive_mask = label_matrix & mask.unsqueeze(1) & mask.unsqueeze(0)
        negative_mask = ~label_matrix & mask.unsqueeze(1) & mask.unsqueeze(0)
        
        # Compute loss
        exp_sim = torch.exp(sim_matrix)
        positive_sim = (exp_sim * positive_mask).sum(dim=1)
        negative_sim = (exp_sim * negative_mask).sum(dim=1)
        
        loss = -torch.log(positive_sim / (positive_sim + negative_sim + 1e-8))
        loss = loss[mask].mean()
        
        return loss
