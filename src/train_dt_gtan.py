# src/train_dt_gtan.py
from duckdb import torch
from torch import device
from src.data.dgl_dataset import load_graph
from src.models.dt_gtan import DT_GTAN
from src.train import prepare_data


def train_dt_gtan(cfg, mcfg):
    """Training script for DT-GTAN"""
    
    # Load data (same as before)
    g = load_graph(cfg['dataset'], cfg['paths']['graph_bin'])
    x, y, timestamps, train_mask, val_mask, test_mask = prepare_data(g, cfg)
    
    # Create model
    model = DT_GTAN(
        in_dim=x.shape[1],
        hid_dim=mcfg['hid_dim'],
        num_heads=mcfg['heads'],
        dropout=mcfg['dropout']
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    
    best_f1 = -1
    for epoch in range(cfg['epochs']):
        model.train()
        
        # Forward pass
        probs, preds, embs, thresholds = model(
            g, x, timestamps, y, train_mask
        )
        
        # Compute loss
        loss, loss_dict = model.compute_loss(
            probs, preds, embs, y, train_mask
        )
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Evaluate
        if (epoch + 1) % cfg['val_every'] == 0:
            val_results = evaluate_with_dynamic_threshold(
                model, g, x, timestamps, y, val_mask
            )
            
            print(f"Epoch {epoch+1} | Loss: {loss:.4f}")
            print(f"  BCE: {loss_dict['bce']:.4f}")
            print(f"  Contrastive: {loss_dict['contrastive']:.4f}")
            print(f"  Val AUC: {val_results['auc']:.4f}")
            print(f"  Val F1: {val_results['f1']:.4f}")
            print(f"  Avg Threshold: {thresholds[val_mask].mean():.3f}")
            
            if val_results['f1'] > best_f1:
                best_f1 = val_results['f1']
                save_checkpoint(model, epoch, val_results)
