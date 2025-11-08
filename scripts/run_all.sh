#!/usr/bin/env bash
set -euo pipefail

echo "🚀 Running all CCFD experiments..."

# Activate environment
source .venv/bin/activate || true

# 1) Preprocess data
echo ""
echo "📊 Step 1: Preprocessing data..."
python -m src.data.preprocess --all

# 2) Train baseline models on all datasets
echo ""
echo "🔥 Step 2: Training baseline models (RGCN)..."

echo "  → Training on Yelp..."
python -m src.train \
  --cfg configs/yelp.yaml \
  --model-cfg configs/model_gnn.yaml \
  --model rgcn \
  --save-dir experiments/yelp

echo "  → Training on Amazon..."
python -m src.train \
  --cfg configs/amazon.yaml \
  --model-cfg configs/model_gnn.yaml \
  --model rgcn \
  --save-dir experiments/amazon

# Uncomment if S-FFSD data is available
# echo "  → Training on S-FFSD..."
# python -m src.train \
#   --cfg configs/s_ffsd.yaml \
#   --model-cfg configs/model_gnn.yaml \
#   --model rgcn \
#   --save-dir experiments/s_ffsd

# 3) Train GTAN models
echo ""
echo "⚡ Step 3: Training GTAN models..."

echo "  → GTAN on Yelp..."
python -m src.train \
  --cfg configs/yelp.yaml \
  --model-cfg configs/model_gtan.yaml \
  --model gtan \
  --save-dir experiments/yelp

echo "  → GTAN on Amazon..."
python -m src.train \
  --cfg configs/amazon.yaml \
  --model-cfg configs/model_gtan.yaml \
  --model gtan \
  --save-dir experiments/amazon

# 4) Optional: Train RGAT models
echo ""
echo "🎯 Step 4: Training RGAT models (optional)..."

echo "  → RGAT on Yelp..."
python -m src.train \
  --cfg configs/yelp.yaml \
  --model-cfg configs/model_gnn.yaml \
  --model rgat \
  --save-dir experiments/yelp

echo ""
echo "✅ All experiments completed!"
echo "📁 Results saved in experiments/"
echo ""
echo "To view results:"
echo "  - Check logs in experiments/*/"
echo "  - Run evaluation: python -m src.eval"
echo "  - Generate paper figures: python -m src.ablation"