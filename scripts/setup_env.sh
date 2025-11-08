#!/usr/bin/env bash
set -euo pipefail

echo "🔧 Setting up CCFD environment..."

# Check Python version
python3 -V || { echo "❌ Python not found!"; exit 1; }

# Option A: Using venv (recommended)
echo "📦 Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

echo "⬆️  Upgrading pip..."
pip install --upgrade pip

echo "📚 Installing dependencies..."
pip install -r requirements.txt

echo "✅ Environment setup complete!"
echo "👉 Activate with: source .venv/bin/activate"

# Option B: Using conda (uncomment if preferred)
# conda create -n ccfd python=3.10 -y
# conda activate ccfd
# pip install -r requirements.txt