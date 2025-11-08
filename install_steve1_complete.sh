#!/bin/bash
# STEVE-1 Complete Installation Script
# Fixes gym 0.19 dependency issue and installs all requirements
# Author: Claude (DevOps Engineer)
# Date: November 7, 2025

set -e  # Exit on error

echo "=================================================="
echo "STEVE-1 Installation Script"
echo "=================================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_info() {
    echo -e "${YELLOW}[i]${NC} $1"
}

# Check if conda is available
if ! command -v conda &> /dev/null; then
    print_error "conda not found. Please install Miniconda or Anaconda first."
    exit 1
fi

print_status "Found conda installation"

# Check if steve1 environment exists
if conda env list | grep -q "steve1"; then
    print_info "steve1 environment already exists"
else
    print_info "Creating steve1 conda environment with Python 3.10..."
    conda create -n steve1 python=3.10 -y
    print_status "Created steve1 environment"
fi

# Activate environment
print_info "Activating steve1 environment..."
eval "$(conda shell.bash hook)"
conda activate steve1

print_status "Environment activated: $(which python)"

# Step 1: Build patched gym wheel if not exists
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GYM_PATCH_DIR="$HOME/gym-patch"
GYM_WHEEL="$GYM_PATCH_DIR/dist/gym-0.19.0-py3-none-any.whl"

if [ ! -f "$GYM_WHEEL" ]; then
    print_info "Building patched gym 0.19.0 wheel..."

    # Clone gym if not exists
    if [ ! -d "$GYM_PATCH_DIR" ]; then
        print_info "Cloning gym repository..."
        git clone https://github.com/openai/gym.git "$GYM_PATCH_DIR"
    fi

    cd "$GYM_PATCH_DIR"
    git checkout 0.19.0

    # Patch the opencv-python dependency bug
    print_info "Patching setup.py..."
    sed -i "s/'opencv-python>=3.'/'opencv-python>=3.0.0'/" setup.py

    # Build wheel
    print_info "Building wheel..."
    pip install wheel build
    python -m build --wheel

    print_status "Patched gym wheel built: $GYM_WHEEL"
    cd "$SCRIPT_DIR"
else
    print_status "Found existing patched gym wheel"
fi

# Step 2: Install PyTorch with CUDA 11.7
print_info "Installing PyTorch 2.0.1 with CUDA 11.7..."
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu117
print_status "PyTorch installed"

# Step 3: Install patched gym
print_info "Installing patched gym 0.19.0..."
pip install --force-reinstall "$GYM_WHEEL"
print_status "Patched gym installed"

# Step 4: Install VPT dependencies
print_info "Installing VPT dependencies..."
pip install gym3 attrs opencv-python
print_status "VPT dependencies installed"

# Step 5: Install MineDojo without dependencies (to avoid gym conflict)
print_info "Installing MineDojo (without dependencies)..."
pip install --no-deps minedojo
print_status "MineDojo installed"

# Step 6: Clone and install MineCLIP
MINECLIP_DIR="$HOME/MineCLIP"
if [ ! -d "$MINECLIP_DIR" ]; then
    print_info "Cloning MineCLIP repository..."
    git clone https://github.com/MineDojo/MineCLIP "$MINECLIP_DIR"
fi

print_info "Installing MineCLIP (without dependencies)..."
cd "$MINECLIP_DIR"
pip install --no-deps -e .
cd "$SCRIPT_DIR"
print_status "MineCLIP installed"

# Step 7: Install MineCLIP/MineDojo dependencies manually
print_info "Installing MineCLIP/MineDojo dependencies..."
pip install ftfy regex einops kornia transformers tokenizers accelerate gdown wandb \
    dm-tree coloredlogs daemoniker hydra-core importlib-resources jsonlines lxml \
    multiprocess mypy-extensions praw Pyro4 pytest wget xmltodict
print_status "Dependencies installed"

# Step 8: Install STEVE-1
print_info "Installing STEVE-1..."
cd "$SCRIPT_DIR"
pip install -e .
print_status "STEVE-1 installed"

# Step 9: Verify installation
print_info "Verifying installation..."
python -c "
import torch
print('✓ PyTorch', torch.__version__, 'CUDA available:', torch.cuda.is_available())
import gym
print('✓ gym', gym.__version__)
import steve1
print('✓ STEVE-1 imported successfully')
import minedojo
print('✓ MineDojo imported successfully')
" && print_status "Installation verified successfully!" || print_error "Verification failed"

echo ""
echo "=================================================="
echo "Installation Complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Download model weights: bash download_weights.sh"
echo "2. Run agent: bash run_agent/1_gen_paper_videos.sh"
echo ""
echo "Environment: steve1"
echo "Activate with: conda activate steve1"
echo ""
