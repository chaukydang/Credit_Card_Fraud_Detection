import dgl
import torch
import pandas as pd
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.logging import info
from utils.io import ensure_dir

DATA_PROCESSED = 'data/processed'

def compute_neighbor_features(g: dgl.DGLGraph, name: str):
    """Compute basic neighbor statistics for nodes"""
    info(f"Computing neighbor features for {name}...")
    
    # Detect if graph is heterogeneous
    is_hetero = len(g.etypes) > 1 or len(g.ntypes) > 1
    
    # Get node type
    if len(g.ntypes) == 1:
        ntype = g.ntypes[0]
        num_nodes = g.num_nodes()
    else:
        # For heterogeneous graphs, get main node type
        ntype = max(g.ntypes, key=lambda t: g.num_nodes(t))
        num_nodes = g.num_nodes(ntype)
    
    info(f"  Node type: {ntype}, Nodes: {num_nodes}, Hetero: {is_hetero}, Edge types: {len(g.etypes)}")
    
    # Initialize degree counters
    in_deg = torch.zeros(num_nodes, 1)
    out_deg = torch.zeros(num_nodes, 1)
    
    # Compute degrees
    if is_hetero:
        info(f"  Computing degrees for heterogeneous graph...")
        info(f"  Canonical edge types: {g.canonical_etypes}")
        # Sum degrees across all edge types
        for etype in g.canonical_etypes:
            src_type, edge_name, dst_type = etype
            try:
                if dst_type == ntype:
                    deg = g.in_degrees(etype=etype).float().unsqueeze(1)
                    in_deg += deg
                if src_type == ntype:
                    deg = g.out_degrees(etype=etype).float().unsqueeze(1)
                    out_deg += deg
            except Exception as e:
                info(f"  Warning: Could not compute degree for {etype}: {e}")
    else:
        # Homogeneous graph - need to specify etype even for single edge type
        if len(g.canonical_etypes) > 0:
            etype = g.canonical_etypes[0]
            info(f"  Using edge type: {etype}")
            in_deg = g.in_degrees(etype=etype).float().unsqueeze(1)
            out_deg = g.out_degrees(etype=etype).float().unsqueeze(1)
        else:
            # Fallback for older DGL versions
            in_deg = g.in_degrees().float().unsqueeze(1)
            out_deg = g.out_degrees().float().unsqueeze(1)
    
    # Get labels
    label = g.ndata.get('label') if not is_hetero else g.nodes[ntype].data.get('label')
    
    # Skip risk features for now (can add later)
    info(f"  Skipping risk features computation (use basic degrees only)")
    risk_in_deg = torch.zeros_like(in_deg)
    risk_out_deg = torch.zeros_like(out_deg)
    
    # Create DataFrame
    features = torch.cat([in_deg, out_deg, risk_in_deg, risk_out_deg], dim=1)
    df = pd.DataFrame(
        features.numpy(),
        columns=['in_deg', 'out_deg', 'risk_in_deg', 'risk_out_deg']
    )
    
    # Summary statistics
    info(f"  Features summary:")
    info(f"    Avg in-degree: {in_deg.mean().item():.2f}")
    info(f"    Avg out-degree: {out_deg.mean().item():.2f}")
    
    return df


def build_neighbor_features():
    """Build neighbor features for all datasets"""
    datasets = [
        ('yelp', 'graph-yelp.bin', 'yelp_neigh_feat.csv'),
        ('amazon', 'graph-amazon.bin', 'amazon_neigh_feat.csv'),
        ('s_ffsd', 'graph-S-FFSD.bin', 'S-FFSD_neigh_feat.csv')
    ]
    
    for name, bin_file, csv_file in datasets:
        graph_path = f"{DATA_PROCESSED}/{bin_file}"
        
        if not os.path.exists(graph_path):
            info(f"⚠️  Skipping {name}: graph not found at {graph_path}")
            continue
        
        try:
            # Load graph
            info(f"Loading graph: {name}")
            graphs, _ = dgl.load_graphs(graph_path)
            g = graphs[0]
            
            # Compute features
            df = compute_neighbor_features(g, name)
            
            # Save CSV
            out_csv = f"{DATA_PROCESSED}/{csv_file}"
            ensure_dir(out_csv)
            df.to_csv(out_csv, index=False)
            info(f"✅ Saved neighbor features to {out_csv} ({len(df)} nodes)")
            
        except Exception as e:
            info(f"❌ Error processing {name}: {e}")
            import traceback
            traceback.print_exc()