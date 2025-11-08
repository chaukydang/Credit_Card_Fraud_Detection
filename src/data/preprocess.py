# src/data/preprocess.py
"""Main preprocessing script"""
import argparse
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data.dgl_dataset import build_or_load_graphs
from data.temporal_edges import build_neighbor_features
from utils.logging import info

def main():
    parser = argparse.ArgumentParser(description='Preprocess CCFD datasets')
    parser.add_argument('--all', action='store_true', help='Process all datasets')
    parser.add_argument('--dataset', type=str, choices=['yelp', 'amazon', 's_ffsd'], help='Process specific dataset')
    args = parser.parse_args()
    
    info("🚀 Starting preprocessing...")
    
    # Build graphs
    build_or_load_graphs()
    
    # Build neighbor features
    build_neighbor_features()
    
    info("✅ Preprocessing complete!")

if __name__ == "__main__":
    main()