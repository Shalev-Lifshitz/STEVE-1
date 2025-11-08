# STEVE-1 File Reference

Quick reference for all important files and locations.

---

## Key Deliverables

### 1. Patched Gym Wheel
```
/home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl
```
The fixed gym 0.19.0 wheel with opencv-python dependency corrected.

### 2. Installation Script
```
/home/neo/STEVE-1/install_steve1_complete.sh
```
Automated installation script - run with `bash install_steve1_complete.sh`

---

## Documentation Files

### Entry Point
```
/home/neo/STEVE-1/START_HERE.md
```
Read this first - overview and quick links

### Installation Guides
```
/home/neo/STEVE-1/INSTALLATION_SUMMARY.md     # What was done
/home/neo/STEVE-1/INSTALLATION_COMPLETE.md    # Comprehensive guide
/home/neo/STEVE-1/QUICK_START.md              # Fast reference
/home/neo/STEVE-1/GYM_PATCH_README.md         # Patch details
```

### Original Documentation
```
/home/neo/STEVE-1/README.md                   # STEVE-1 original README
```

---

## Source Code Locations

### STEVE-1
```
/home/neo/STEVE-1/                            # Main repository (editable)
/home/neo/STEVE-1/steve1/                     # Python package
```

### MineCLIP
```
/home/neo/MineCLIP/                           # MineCLIP repository (editable)
/home/neo/MineCLIP/mineclip/                  # Python package
```

### Patched Gym Source
```
/home/neo/gym-patch/                          # Gym 0.19.0 source (patched)
/home/neo/gym-patch/setup.py                  # Patched setup file
```

---

## Conda Environment

### Environment Location
```
/home/neo/miniconda3/envs/steve1/             # Conda environment
/home/neo/miniconda3/envs/steve1/bin/python   # Python executable
```

### Activation
```bash
conda activate steve1
```

---

## Scripts

### Installation
```
/home/neo/STEVE-1/install_steve1_complete.sh  # Full installation
```

### Model Weights
```
/home/neo/STEVE-1/download_weights.sh         # Download pretrained weights
```

### Running Agent
```
/home/neo/STEVE-1/run_agent/1_gen_paper_videos.sh
/home/neo/STEVE-1/run_agent/2_gen_vid_for_text_prompt.sh
/home/neo/STEVE-1/run_agent/3_run_interactive_session.sh
```

### Training
```
/home/neo/STEVE-1/train/1_generate_dataset.sh
/home/neo/STEVE-1/train/2_create_sampling.sh
/home/neo/STEVE-1/train/3_train.sh
/home/neo/STEVE-1/train/4_train_prior.sh
```

---

## Quick Commands

### Activate Environment
```bash
conda activate steve1
```

### Verify Installation
```bash
python -c "import torch, gym, steve1; print('✓ All working!')"
```

### Check Installed Packages
```bash
conda list | grep -E "(torch|gym|steve1|minedojo|mineclip)"
```

### Reinstall
```bash
cd /home/neo/STEVE-1
bash install_steve1_complete.sh
```

---

## Model Weights (After Download)

Weights will be downloaded to:
```
/home/neo/STEVE-1/weights/
├── vpt/                   # VPT foundation model
├── mineclip/              # MineCLIP model
└── steve1/                # STEVE-1 prior model
```

---

## Logs and Output

Default output locations:
```
/home/neo/STEVE-1/logs/           # Training logs
/home/neo/STEVE-1/videos/         # Generated videos
/home/neo/STEVE-1/checkpoints/    # Model checkpoints
```

---

## Environment Variables

Set these if needed:
```bash
export CUDA_VISIBLE_DEVICES=0     # Select GPU
export MINEDOJO_HEADLESS=1        # Headless mode (MineDojo)
```

For STEVE-1, use `xvfb-run` instead of MINEDOJO_HEADLESS.

---

## Python Imports

```python
# Core imports
import torch
import gym
import steve1

# MineDojo/MineCLIP
import minedojo
import mineclip

# Utilities
import numpy as np
from PIL import Image
```

---

## Common Paths in Code

When writing Python code:

```python
import os

# Project root
PROJECT_ROOT = "/home/neo/STEVE-1"

# Weights
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")

# Output
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# Config
CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
```

---

## Troubleshooting Files

If you encounter issues, check:

1. Installation log: Run installation script to see detailed output
2. Python path: `python -c "import sys; print(sys.path)"`
3. Conda environment: `conda info --envs`
4. Package versions: `pip list | grep -E "(torch|gym|steve1)"`

---

## Backup Important Files

These files are critical and should be backed up:

```
/home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl
/home/neo/STEVE-1/install_steve1_complete.sh
/home/neo/STEVE-1/*.md  (all documentation)
```

---

## Quick Navigation

```bash
# Go to STEVE-1
cd /home/neo/STEVE-1

# Go to MineCLIP
cd /home/neo/MineCLIP

# Go to patched gym
cd /home/neo/gym-patch

# Go to conda env
cd /home/neo/miniconda3/envs/steve1
```

---

*Last updated: November 7, 2025*
