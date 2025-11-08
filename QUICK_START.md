# STEVE-1 Quick Start Guide

## Installation (One Command)

```bash
cd /home/neo/STEVE-1
bash install_steve1_complete.sh
```

## Activate Environment

```bash
conda activate steve1
```

## Verify Installation

```bash
python -c "import torch, gym, steve1; print('✓ All packages working!')"
```

## Download Weights

```bash
bash download_weights.sh
```

## Run Agent

```bash
# Generate paper videos
bash run_agent/1_gen_paper_videos.sh

# Custom text prompt
bash run_agent/2_gen_vid_for_text_prompt.sh

# Interactive (requires display)
bash run_agent/3_run_interactive_session.sh
```

## Headless Server

```bash
sudo apt-get install xvfb
xvfb-run python your_script.py
```

## Troubleshooting

### CUDA not available
```bash
pip uninstall -y torch torchvision torchaudio
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
  --index-url https://download.pytorch.org/whl/cu117
```

### Wrong gym version
```bash
pip install --force-reinstall /home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl
```

### Import errors
```bash
conda activate steve1
python -c "import sys; print(sys.path)"  # Check Python path
which python  # Should be in steve1 env
```

## Key Paths

- **Environment:** `/home/neo/miniconda3/envs/steve1`
- **Patched gym:** `/home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl`
- **MineCLIP:** `/home/neo/MineCLIP/` (editable)
- **STEVE-1:** `/home/neo/STEVE-1/` (editable)

## Requirements

- **Python:** 3.10
- **CUDA:** 11.7+
- **GPU:** 8GB+ VRAM
- **Disk:** ~10GB for models

## Support

- **Full Documentation:** `INSTALLATION_COMPLETE.md`
- **Installation Script:** `install_steve1_complete.sh`
- **Original README:** `README.md`
