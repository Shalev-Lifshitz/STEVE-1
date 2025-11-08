#!/bin/bash
set -e

echo "=== Installing STEVE-1 Dependencies ==="

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

echo "Step 1/7: PyTorch already installed ✓"

echo "Step 2/7: Installing MineDojo and MineCLIP..."
pip install minedojo git+https://github.com/MineDojo/MineCLIP

echo "Step 3/7: Installing MineRL..."
pip install git+https://github.com/minerllabs/minerl@v1.0.1

echo "Step 4/7: Installing VPT requirements..."
pip install gym==0.19 gym3 attrs opencv-python

echo "Step 5/7: Installing additional requirements..."
pip install gdown tqdm accelerate==0.18.0 wandb

echo "Step 6/7: Installing steve1 locally..."
pip install -e .

echo "Step 7/7: Installing xvfb for headless operation..."
sudo apt-get update && sudo apt-get install -y xvfb

echo "=== Installation Complete! ==="
echo ""
echo "To download weights, run:"
echo "  . download_weights.sh"
echo ""
echo "To activate the environment:"
echo "  conda activate steve1"
