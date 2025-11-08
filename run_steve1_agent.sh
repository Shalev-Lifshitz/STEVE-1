#!/bin/bash
# STEVE-1 Agent Runner
# Proper environment setup and execution wrapper
#
# Usage:
#   bash run_steve1_agent.sh "your prompt here"
#   bash run_steve1_agent.sh "chop tree" --gameplay_length 500

set -e  # Exit on error

# Navigate to STEVE-1 root directory (required for relative paths)
cd /home/neo/STEVE-1

# Initialize and activate conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

# CRITICAL: Add MineCLIP to Python path
export PYTHONPATH=/home/neo/MineCLIP:$PYTHONPATH

# Parse command line arguments
TEXT_PROMPT="$1"
shift || true  # Remove first arg, ignore if no args

# If no prompt provided, show usage
if [ -z "$TEXT_PROMPT" ]; then
    echo "STEVE-1 Agent Runner"
    echo
    echo "Usage:"
    echo "  bash run_steve1_agent.sh \"text prompt\" [additional args]"
    echo
    echo "Examples:"
    echo "  bash run_steve1_agent.sh \"chop tree\""
    echo "  bash run_steve1_agent.sh \"build house\" --gameplay_length 1000"
    echo "  bash run_steve1_agent.sh \"find diamond\" --text_cond_scale 8.0"
    echo
    echo "Default settings:"
    echo "  --in_model: data/weights/vpt/2x.model"
    echo "  --in_weights: data/weights/steve1/steve1.weights"
    echo "  --prior_weights: data/weights/steve1/steve1_prior.pt"
    echo "  --text_cond_scale: 6.0"
    echo "  --gameplay_length: 1000 (33 seconds at 30 FPS)"
    echo "  --save_dirpath: data/generated_videos/"
    echo
    exit 1
fi

echo "========================================="
echo "STEVE-1 Agent Execution"
echo "========================================="
echo "  Prompt: \"$TEXT_PROMPT\""
echo "  Working Dir: $(pwd)"
echo "  Python: $(which python)"
echo "  PYTHONPATH: $PYTHONPATH"
echo "========================================="
echo

# Run the agent
python steve1/run_agent/run_agent.py \
    --custom_text_prompt "$TEXT_PROMPT" \
    "$@"

EXIT_CODE=$?

echo
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Agent execution completed successfully"
    echo "========================================="
    echo
    echo "Generated video saved to: data/generated_videos/"
    ls -lh data/generated_videos/*.mp4 | tail -1
else
    echo "✗ Agent execution failed (exit code: $EXIT_CODE)"
    echo "========================================="
fi

exit $EXIT_CODE
