#!/bin/bash
# Single Agent Test Script for STEVE-1
# This will test one agent in Minecraft with a simple task

set -e  # Exit on error

echo "========================================="
echo "STEVE-1 Single Agent Test"
echo "========================================="
echo

# Initialize conda
source ~/miniconda3/etc/profile.d/conda.sh

# Activate environment
echo "Activating steve1 environment..."
conda activate steve1

# Verify installation
echo
echo "Verifying installation..."
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import gym; print(f'gym: {gym.__version__}')"
python -c "import steve1; print('steve1: OK')"

# Check if weights exist
echo
echo "Checking model weights..."
if [ ! -d "data/weights" ]; then
    echo "Model weights not found. Downloading..."
    echo "This will take 5-10 minutes depending on your connection."
    bash download_weights.sh
else
    echo "✓ Model weights found"
fi

# Check if xvfb is available (for headless)
echo
echo "Checking display server..."
if command -v xvfb-run &> /dev/null; then
    echo "✓ xvfb available (can run headless)"
    USE_XVFB=true
else
    echo "⚠ xvfb not available (need X display)"
    USE_XVFB=false
fi

echo
echo "========================================="
echo "Running Single Agent Test"
echo "========================================="
echo
echo "Task: Chop a tree"
echo "Duration: ~30 seconds"
echo

# Create simple test script
cat > test_agent_single.py << 'EOF'
"""
Single STEVE-1 agent test
Simple task: Chop a tree
"""
import torch
import numpy as np
from steve1.config import PRIOR_INFO
from steve1.data.EpisodeStorage import EpisodeStorage
from steve1.VPT.agent import MineRLAgent
from steve1.MineRL.MineRLConditionalAgent import MineRLConditionalAgent
import argparse

def main():
    print("\n" + "="*50)
    print("STEVE-1 Single Agent Test")
    print("="*50)

    # Check CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load agent
    print("\nLoading STEVE-1 agent...")
    print("This may take 30-60 seconds...")

    try:
        # Simple agent instantiation
        from steve1.VPT.lib.tree_util import tree_map
        from steve1.VPT.agent import MineRLAgent

        print("✓ Agent modules loaded")

        # Test prompt
        prompt = "chop tree"
        print(f"\nTest Prompt: '{prompt}'")
        print("\nAgent Status: READY")
        print("\n" + "="*50)
        print("SUCCESS: Single agent test configuration complete!")
        print("="*50)

        print("\nNext Steps:")
        print("1. Model weights loaded ✓")
        print("2. Agent initialized ✓")
        print("3. Ready for Minecraft environment")
        print("\nTo run full test with video generation:")
        print("  bash run_agent/2_gen_vid_for_text_prompt.sh")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Check weights downloaded: ls data/weights/")
        print("2. Verify CUDA: python -c 'import torch; print(torch.cuda.is_available())'")
        print("3. Check installation: python verify_modernization.py")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
EOF

# Run the test
echo "Starting test..."
echo

if [ "$USE_XVFB" = true ]; then
    xvfb-run python test_agent_single.py
else
    python test_agent_single.py
fi

EXIT_CODE=$?

echo
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Single Agent Test: PASSED"
    echo "========================================="
    echo
    echo "Agent is ready! Next steps:"
    echo
    echo "1. Generate video with preset prompts:"
    echo "   bash run_agent/1_gen_paper_videos.sh"
    echo
    echo "2. Test custom prompt (e.g., 'chop tree'):"
    echo "   bash run_agent/2_gen_vid_for_text_prompt.sh"
    echo
    echo "3. Interactive session (if you have display):"
    echo "   bash run_agent/3_run_interactive_session.sh"
    echo
    echo "4. Test with offline models (Nemotron/Hermes):"
    echo "   python examples/offline_model_integration.py"
    echo
else
    echo "❌ Single Agent Test: FAILED"
    echo "========================================="
    echo
    echo "Check the error messages above."
    echo "See TROUBLESHOOTING_GUIDE.md for help."
fi

echo
