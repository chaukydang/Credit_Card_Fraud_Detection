"""Training script for fraud detection models"""
import argparse
import yaml
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import dgl
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.rgcn_baseline import RGCNBinary
from models.rgat_baseline import RGATBinary
from models.gtan_skeleton import GTANLike
from data.dgl_dataset import load_graph
from utils.metrics import BinaryMetrics
from utils.seed import set_seed
from utils.logging import info, warn, error
from utils.io import ensure_dir


def load_config(cfg_path: str, model_cfg_path: str):
    """Load configuration files"""
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    with open(model_cfg_path, 'r') as f:
        mcfg = yaml.safe_load(f)
    return cfg, mcfg


def prepare_data(g, cfg):
    """Prepare graph data for training"""
    # Get node type
    if len(g.ntypes) == 1:
        ntype = g.ntypes[0]
    else:
        # Get main node type (usually 'user' or node type with most nodes)
        ntype = max(g.ntypes, key=lambda t: g.num_nodes(t))
    
    info(f"Using node type: {ntype}")
    
    # Get features and labels
    if len(g.ntypes) > 1:
        x = g.nodes[ntype].data.get('feature')
        y = g.nodes[ntype].data.get('label').float()
        train_mask = g.nodes[ntype].data.get('train_mask', torch.ones(g.num_nodes(ntype), dtype=torch.bool))
        val_mask = g.nodes[ntype].data.get('val_mask', torch.zeros(g.num_nodes(ntype), dtype=torch.bool))
        test_mask = g.nodes[ntype].data.get('test_mask', torch.zeros(g.num_nodes(ntype), dtype=torch.bool))
    else:
        x = g.ndata.get('feature')
        y = g.ndata.get('label').float()
        train_mask = g.ndata.get('train_mask', torch.ones(g.num_nodes(), dtype=torch.bool))
        val_mask = g.ndata.get('val_mask', torch.zeros(g.num_nodes(), dtype=torch.bool))
        test_mask = g.ndata.get('test_mask', torch.zeros(g.num_nodes(), dtype=torch.bool))
    
    # Create splits if not present
    if not val_mask.any():
        warn("No validation mask found, using 10% of training data")
        train_idx = train_mask.nonzero().squeeze()
        n_val = max(1, int(0.1 * len(train_idx)))
        perm = torch.randperm(len(train_idx))
        val_idx = train_idx[perm[:n_val]]
        train_idx = train_idx[perm[n_val:]]
        
        train_mask.fill_(False)
        val_mask.fill_(False)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
    
    if not test_mask.any():
        warn("No test mask found, using validation set for testing")
        test_mask = val_mask.clone()
    
    info(f"Data split - Train: {train_mask.sum()}, Val: {val_mask.sum()}, Test: {test_mask.sum()}")
    info(f"Class distribution - Fraud: {y.sum():.0f} ({100*y.mean():.1f}%), Benign: {(~y.bool()).sum():.0f}")
    
    return ntype, x, y, train_mask, val_mask, test_mask


def create_model(model_name: str, mcfg: dict, in_dim: int, rel_names: list, device):
    """Create model based on configuration"""
    if model_name == 'rgcn':
        model = RGCNBinary(
            in_dim=in_dim,
            hid_dim=mcfg['gnn']['hid_dim'],
            rel_names=rel_names,
            num_layers=mcfg['gnn']['num_layers'],
            dropout=mcfg['gnn']['dropout']
        ).to(device)
        
    elif model_name == 'rgat':
        model = RGATBinary(
            in_dim=in_dim,
            hid_dim=mcfg.get('gnn', {}).get('hid_dim', 128),
            num_heads=mcfg.get('gnn', {}).get('heads', 4),
            num_layers=mcfg.get('gnn', {}).get('num_layers', 2),
            dropout=mcfg.get('gnn', {}).get('dropout', 0.5)
        ).to(device)
        
    elif model_name == 'gtan':
        model = GTANLike(
            in_dim=in_dim,
            hid_dim=mcfg['enc']['hid_dim'],
            out_dim=mcfg['enc']['out_dim'],
            heads=mcfg['enc']['heads'],
            depth=mcfg['enc']['depth'],
            dropout=mcfg['enc']['dropout'],
            use_risk=mcfg['risk']['use_risk_embed'],
            risk_dim=mcfg['risk']['risk_embed_dim'],
            center_masking=mcfg['risk']['center_masking']
        ).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    info(f"Created model: {model_name}")
    info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


def train_epoch(model, g, x, y, train_mask, risk_ids, optimizer, loss_fn, device, model_name, ntype):
    """Train for one epoch"""
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    if model_name == 'rgcn':
        if len(g.ntypes) > 1:
            probs = model(g, {ntype: x})
        else:
            probs = model(g, x)
    elif model_name == 'gtan':
        probs = model(g, x, risk_ids=risk_ids, train_mask=train_mask)
    else:
        probs = model(g, x)
    
    # Compute loss
    loss = loss_fn(probs[train_mask], y[train_mask])
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    return loss.item(), probs.detach()


@torch.no_grad()
def evaluate(model, g, x, y, mask, risk_ids, metrics, model_name, ntype):
    """Evaluate model on given mask"""
    model.eval()
    
    # Forward pass
    if model_name == 'rgcn':
        if len(g.ntypes) > 1:
            probs = model(g, {ntype: x})
        else:
            probs = model(g, x)
    elif model_name == 'gtan':
        probs = model(g, x, risk_ids=risk_ids, train_mask=None)
    else:
        probs = model(g, x)
    
    # Compute metrics
    results = metrics(probs[mask].cpu(), y[mask].cpu())
    return results


def train_model(cfg_path: str, model_cfg_path: str, model_name: str, save_dir: str = None):
    """Main training function"""
    # Load configs
    cfg, mcfg = load_config(cfg_path, model_cfg_path)
    set_seed(cfg['train']['seed'])
    
    # Setup device
    # DGL 1.1.3 doesn't support MPS, so use CPU for MacOS
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        if torch.backends.mps.is_available():
            info("MPS detected but DGL doesn't support it yet, using CPU")
    info(f"Using device: {device}")
    
    # Load graph
    info(f"Loading dataset: {cfg['dataset']}")
    g = load_graph(cfg['dataset'], cfg['paths']['graph_bin'])
    
    # Prepare data
    ntype, x, y, train_mask, val_mask, test_mask = prepare_data(g, cfg)
    
    # Move to device
    g = g.to(device)
    x = x.to(device)
    y = y.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)
    
    # Create risk IDs for GTAN
    risk_ids = None
    if model_name == 'gtan':
        risk_ids = y.clone().long()
        risk_ids[~train_mask] = 2  # Unlabeled
        risk_ids = risk_ids.to(device)
    
    # Get relation names
    rel_names = g.etypes if len(g.etypes) > 0 else ['_E']
    info(f"Relation types: {rel_names}")
    
    # Create model
    model = create_model(model_name, mcfg, x.shape[1], rel_names, device)
    
    # Optimizer and loss
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay']
    )
    loss_fn = nn.BCELoss()
    metrics = BinaryMetrics()
    
    # Training loop
    best_val_auc = -1
    best_state = None
    patience = 10
    patience_counter = 0
    
    info("Starting training...")
    for epoch in range(cfg['train']['epochs']):
        # Train
        loss, _ = train_epoch(model, g, x, y, train_mask, risk_ids, 
                             optimizer, loss_fn, device, model_name, ntype)
        
        # Evaluate
        if (epoch + 1) % cfg['train']['val_every'] == 0:
            val_results = evaluate(model, g, x, y, val_mask, risk_ids, 
                                  metrics, model_name, ntype)
            
            info(f"Epoch {epoch+1:03d} | Loss: {loss:.4f} | "
                 f"Val AUC: {val_results['auc']:.4f} | "
                 f"Val AP: {val_results['ap']:.4f} | "
                 f"Val F1: {val_results['f1']:.4f}")
            
            # Save best model
            if val_results['auc'] > best_val_auc:
                best_val_auc = val_results['auc']
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                info(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model and evaluate on test set
    if best_state is not None:
        model.load_state_dict(best_state)
        info("Loaded best model from validation")
    
    test_results = evaluate(model, g, x, y, test_mask, risk_ids, 
                           metrics, model_name, ntype)
    
    info("=" * 50)
    info(f"TEST RESULTS:")
    info(f"  AUC:  {test_results['auc']:.4f}")
    info(f"  AP:   {test_results['ap']:.4f}")
    info(f"  F1:   {test_results['f1']:.4f}")
    info("=" * 50)
    
    # Save model
    if save_dir:
        ensure_dir(save_dir)
        save_path = os.path.join(save_dir, f"{cfg['dataset']}_{model_name}_best.pt")
        torch.save({
            'model_state_dict': best_state or model.state_dict(),
            'config': cfg,
            'model_config': mcfg,
            'test_results': test_results
        }, save_path)
        info(f"Model saved to {save_path}")
    
    return test_results


def main():
    parser = argparse.ArgumentParser(description='Train fraud detection model')
    parser.add_argument('--cfg', required=True, help='Dataset config file')
    parser.add_argument('--model-cfg', required=True, dest='model_cfg', 
                       help='Model config file')
    parser.add_argument('--model', choices=['rgcn', 'rgat', 'gtan'], 
                       default='rgcn', help='Model type')
    parser.add_argument('--save-dir', dest='save_dir', default='experiments',
                       help='Directory to save model')
    
    args = parser.parse_args()
    
    try:
        train_model(args.cfg, args.model_cfg, args.model, args.save_dir)
    except Exception as e:
        error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()