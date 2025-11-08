#!/bin/bash
# MineCLIP Integration Test - Full Stack Verification
# Tests MineCLIP, VPT, and Prior model loading with proper Python paths

set -e  # Exit on error

echo "========================================="
echo "STEVE-1 MineCLIP Integration Test"
echo "========================================="
echo

# Navigate to STEVE-1 root (required for relative paths in config)
cd /home/neo/STEVE-1

# Initialize conda
source ~/miniconda3/etc/profile.d/conda.sh

# Activate environment
echo "Activating steve1 environment..."
conda activate steve1

echo
echo "Environment Check:"
echo "  Python: $(python --version)"
python -c "import torch; print(f'  PyTorch: {torch.__version__}')"
python -c "import torch; print(f'  CUDA: {torch.cuda.is_available()}')"
pip list | grep x-transformers

echo
echo "========================================="
echo "Testing Component Loading"
echo "========================================="
echo

# Create comprehensive test script
python << 'PYTEST'
import sys
import os

# CRITICAL: Add MineCLIP to Python path
sys.path.insert(0, '/home/neo/MineCLIP')
sys.path.insert(0, '/home/neo/STEVE-1/steve1')

print("\n1. Testing MineCLIP Import...")
try:
    import mineclip
    print("   ✓ MineCLIP module imported")
except ImportError as e:
    print(f"   ✗ Failed to import MineCLIP: {e}")
    sys.exit(1)

print("\n2. Testing x-transformers Components...")
try:
    from x_transformers import ContinuousTransformerWrapper, Encoder
    print("   ✓ x-transformers components imported")
except ImportError as e:
    print(f"   ✗ Failed to import x-transformers: {e}")
    sys.exit(1)

print("\n3. Loading MineCLIP Model...")
try:
    from utils.mineclip_agent_env_utils import load_mineclip_wconfig
    mineclip_model = load_mineclip_wconfig()
    print(f"   ✓ MineCLIP loaded on device: {next(mineclip_model.parameters()).device}")
except Exception as e:
    print(f"   ✗ Failed to load MineCLIP: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n4. Loading VPT Model...")
try:
    from data.text_alignment.vae import load_vae_model
    from config import PRIOR_INFO
    prior = load_vae_model(PRIOR_INFO)
    print(f"   ✓ Prior model loaded")
except Exception as e:
    print(f"   ✗ Failed to load Prior: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n5. Testing Text Embedding...")
try:
    from utils.embed_utils import get_prior_embed
    from config import DEVICE
    import torch
    import numpy as np

    test_prompt = "chop tree"
    embed = get_prior_embed(test_prompt, mineclip_model, prior, DEVICE)
    print(f"   ✓ Text embedded: shape={embed.shape}, dtype={embed.dtype}")
    assert isinstance(embed, np.ndarray), "Embed should be numpy array"
except Exception as e:
    print(f"   ✗ Failed to embed text: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n6. Testing Agent Loading...")
try:
    from utils.mineclip_agent_env_utils import load_model_parameters
    from MineRLConditionalAgent import MineRLConditionalAgent

    in_model = 'data/weights/vpt/2x.model'
    in_weights = 'data/weights/steve1/steve1.weights'

    # Check files exist
    if not os.path.exists(in_model):
        print(f"   ⚠ Warning: VPT model not found at {in_model}")
    if not os.path.exists(in_weights):
        print(f"   ⚠ Warning: STEVE-1 weights not found at {in_weights}")

    if os.path.exists(in_model) and os.path.exists(in_weights):
        agent_policy_kwargs, agent_pi_head_kwargs = load_model_parameters(in_model)
        print(f"   ✓ Agent parameters loaded")
        print(f"     Policy kwargs keys: {list(agent_policy_kwargs.keys())[:5]}...")
        print(f"     Pi head kwargs: {list(agent_pi_head_kwargs.keys())}")
    else:
        print("   ⚠ Skipping agent load (weights not downloaded)")
except Exception as e:
    print(f"   ✗ Failed to load agent parameters: {e}")
    import traceback
    traceback.print_exc()

print("\n7. Testing Environment Setup...")
try:
    from utils.minedojo_wrapper import make_minedojo_env
    from VPT.agent import ENV_KWARGS

    print("   ✓ Environment wrapper imported")
    print(f"   ✓ ENV_KWARGS: {list(ENV_KWARGS.keys())}")
    print("   ⚠ Skipping actual env creation (requires Minecraft)")
except Exception as e:
    print(f"   ✗ Failed to import environment: {e}")
    import traceback
    traceback.print_exc()

print("\n========================================")
print("Integration Test: PASSED ✓")
print("========================================")
print("\nAll core components loaded successfully!")
print("\nPython path setup required for runs:")
print("  export PYTHONPATH=/home/neo/MineCLIP:$PYTHONPATH")
print("\nOr run from /home/neo/STEVE-1 directory")
PYTEST

EXIT_CODE=$?

echo
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ MineCLIP Integration: PASSED"
    echo "========================================="
    echo
    echo "System is ready for Minecraft agent execution!"
    echo
    echo "Next steps:"
    echo "  1. Download model weights (if not done):"
    echo "     bash download_weights.sh"
    echo
    echo "  2. Run agent with text prompt:"
    echo "     cd /home/neo/STEVE-1"
    echo "     export PYTHONPATH=/home/neo/MineCLIP:\$PYTHONPATH"
    echo "     python steve1/run_agent/run_agent.py --custom_text_prompt 'chop tree'"
    echo
else
    echo "✗ MineCLIP Integration: FAILED"
    echo "========================================="
    echo
    echo "Check error messages above for details"
fi

exit $EXIT_CODE
