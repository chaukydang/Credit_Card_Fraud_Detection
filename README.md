# 🔍 CCFD: Credit Card Fraud Detection with GNNs

A research project for fraud detection on YelpChi, Amazon, and S-FFSD datasets using Graph Neural Networks.

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd ccfd
```

### 2. Setup environment
```bash
bash scripts/setup_env.sh
source .venv/bin/activate
```

### 3. Preprocess data
```bash
python -m src.data.preprocess --all
```

### 4. Train models
```bash
# RGCN baseline
python -m src.train --cfg configs/yelp.yaml --model-cfg configs/model_gnn.yaml --model rgcn

# GTAN model
python -m src.train --cfg configs/yelp.yaml --model-cfg configs/model_gtan.yaml --model gtan
```

## 📊 Project Structure
```
ccfd/
├── configs/          # Configuration files
├── data/            # Raw and processed data
├── src/             # Source code
│   ├── models/      # Model architectures
│   ├── data/        # Data processing
│   └── utils/       # Utilities
├── experiments/     # Experiment results
├── scripts/         # Shell scripts
└── paper/          # Paper materials
```

## 🔧 Requirements

- Python 3.8+
- PyTorch 2.0+
- DGL 1.1.3+
- See `requirements.txt` for full list

## 📝 Citation
```bibtex
@article{ccfd2024,
  title={Credit Card Fraud Detection with Graph Neural Networks},
  author={Your Name},
  year={2024}
}
```

## 📄 License

MIT License
