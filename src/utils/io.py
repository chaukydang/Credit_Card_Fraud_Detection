# src/utils/io.py
import os
import yaml

def ensure_dir(path: str):
    """Create directory if it doesn't exist"""
    os.makedirs(os.path.dirname(path) if '.' in os.path.basename(path) else path, exist_ok=True)

def load_config(path: str):
    """Load YAML config file"""
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_config(config: dict, path: str):
    """Save config to YAML file"""
    ensure_dir(path)
    with open(path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
