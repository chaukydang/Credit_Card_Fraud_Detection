# src/utils/metrics.py
import torch
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score

class BinaryMetrics:
    def __init__(self):
        self.auroc = BinaryAUROC()
        self.ap = BinaryAveragePrecision()
        self.f1 = BinaryF1Score()
    
    def __call__(self, probs: torch.Tensor, labels: torch.Tensor):
        return {
            'auc': self.auroc(probs, labels.int()).item(),
            'ap':  self.ap(probs, labels.int()).item(),
            'f1':  self.f1((probs>0.5).int(), labels.int()).item(),
        }
    
    def reset(self):
        self.auroc.reset()
        self.ap.reset()
        self.f1.reset()