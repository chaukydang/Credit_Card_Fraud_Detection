# src/data/dgl_dataset.py
import dgl
import os
from dgl.data import FraudDataset
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.logging import info
from utils.io import ensure_dir

DATA_PROCESSED = 'data/processed'

def save_fraud(name: str, out_path: str):
    """Load DGL FraudDataset and save to .bin file"""
    info(f"Loading DGL FraudDataset({name}) and saving to {out_path}")
    ds = FraudDataset(name)  # 'yelp' or 'amazon'
    g = ds[0]
    dgl.save_graphs(out_path, [g])
    info(f"✅ Saved {name} graph with {g.num_nodes()} nodes, {g.num_edges()} edges")
    return g

def load_graph(dataset: str, graph_path: str):
    """Load graph from .bin file or create from DGL dataset"""
    if os.path.exists(graph_path):
        info(f"Loading graph from {graph_path}")
        graphs, _ = dgl.load_graphs(graph_path)
        return graphs[0]
    
    # Fallback to DGL built-in
    info(f"Graph not found, loading from DGL FraudDataset")
    if dataset in ['yelp', 'amazon']:
        ds = FraudDataset(dataset)
        return ds[0]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

def build_or_load_graphs():
    """Build or verify all dataset graphs"""
    ensure_dir(f"{DATA_PROCESSED}/")
    
    # Process Yelp
    yelp_bin = f"{DATA_PROCESSED}/graph-yelp.bin"
    if not os.path.exists(yelp_bin):
        info("Building Yelp graph...")
        save_fraud('yelp', yelp_bin)
    else:
        info(f"✓ Yelp graph exists at {yelp_bin}")
    
    # Process Amazon
    amazon_bin = f"{DATA_PROCESSED}/graph-amazon.bin"
    if not os.path.exists(amazon_bin):
        info("Building Amazon graph...")
        save_fraud('amazon', amazon_bin)
    else:
        info(f"✓ Amazon graph exists at {amazon_bin}")
    
    # S-FFSD placeholder
    sffsd_bin = f"{DATA_PROCESSED}/graph-S-FFSD.bin"
    if not os.path.exists(sffsd_bin):
        info(f"⚠️  S-FFSD graph not found at {sffsd_bin}")
        info("   You need to implement S-FFSD CSV-to-graph conversion")
    else:
        info(f"✓ S-FFSD graph exists at {sffsd_bin}")