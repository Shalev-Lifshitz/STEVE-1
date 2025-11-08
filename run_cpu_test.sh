#!/bin/bash
# Force CPU-only mode for STEVE-1 test
export CUDA_VISIBLE_DEVICES=""
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

python steve1/run_agent/run_agent.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --custom_text_prompt "walk forward" \
  --gameplay_length 50 \
  --save_dirpath data/generated_videos/test_walk_cpu
