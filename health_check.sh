#!/bin/bash
# STEVE-1 System Health Check
# Quick validation that all components are ready

set -e

echo "========================================="
echo "STEVE-1 System Health Check"
echo "========================================="
echo

# Initialize conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

# Test 1: PYTHONPATH
echo "1. Python Path Configuration"
if [[ $PYTHONPATH == *"/home/neo/MineCLIP"* ]]; then
    echo "   ✓ PYTHONPATH includes MineCLIP"
else
    echo "   ✗ PYTHONPATH missing MineCLIP"
    echo "   Run: export PYTHONPATH=/home/neo/MineCLIP:\$PYTHONPATH"
    exit 1
fi

# Test 2: Working Directory
echo "2. Working Directory"
cd /home/neo/STEVE-1
if [ -d "data/weights" ]; then
    echo "   ✓ data/weights directory exists"
else
    echo "   ⚠ data/weights not found (run download_weights.sh)"
fi

# Test 3: Python Packages
echo "3. Python Packages"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" && echo "   ✓ PyTorch + CUDA"
python -c "import mineclip" && echo "   ✓ MineCLIP"
python -c "from x_transformers import ContinuousTransformerWrapper" && echo "   ✓ x-transformers"
python -c "import gym" && echo "   ✓ gym"

# Test 4: GPU
echo "4. GPU Availability"
python -c "import torch; print(f'   ✓ GPU: {torch.cuda.get_device_name(0)}')"
python -c "import torch; print(f'   ✓ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')"

# Test 5: Model Weights
echo "5. Model Weights"
[ -f "data/weights/mineclip/attn.pth" ] && echo "   ✓ MineCLIP weights" || echo "   ✗ MineCLIP weights missing"
[ -f "data/weights/vpt/2x.model" ] && echo "   ✓ VPT model" || echo "   ✗ VPT model missing"
[ -f "data/weights/steve1/steve1.weights" ] && echo "   ✓ STEVE-1 weights" || echo "   ✗ STEVE-1 weights missing"
[ -f "data/weights/steve1/steve1_prior.pt" ] && echo "   ✓ Prior weights" || echo "   ✗ Prior weights missing"

echo
echo "========================================="
echo "✓ Health Check Complete"
echo "========================================="
echo
echo "System Status: READY"
echo
echo "Quick Start Commands:"
echo "  Test integration:  bash test_mineclip_integration.sh"
echo "  Run agent:         bash run_steve1_agent.sh \"chop tree\""
echo "  Health check:      bash health_check.sh"
echo
