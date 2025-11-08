# STEVE-1 - Start Here

**Status:** ✅ FULLY INSTALLED AND WORKING
**Date:** November 7, 2025

---

## Installation Status

STEVE-1 has been successfully installed and verified in the `steve1` conda environment.

All dependencies are working, including:
- ✅ PyTorch 2.7.1 with CUDA
- ✅ gym 0.19.0 (patched)
- ✅ MineDojo
- ✅ MineCLIP
- ✅ STEVE-1

---

## Quick Start (3 Steps)

### 1. Activate Environment
```bash
conda activate steve1
```

### 2. Download Model Weights
```bash
cd /home/neo/STEVE-1
bash download_weights.sh
```

### 3. Run Agent
```bash
bash run_agent/1_gen_paper_videos.sh
```

---

## Documentation

### For New Users
- **QUICK_START.md** - Fast reference guide
- **README.md** - Original STEVE-1 documentation

### For Installation/Troubleshooting
- **INSTALLATION_SUMMARY.md** - What was done (read this first)
- **INSTALLATION_COMPLETE.md** - Comprehensive installation guide
- **GYM_PATCH_README.md** - Technical details about the gym fix

### For Reproducibility
- **install_steve1_complete.sh** - Automated installation script

---

## What Was the Problem?

STEVE-1 requires gym 0.19.0, which had a bug preventing installation on modern systems:

```python
# Bug in gym 0.19.0 setup.py
'opencv-python>=3.'  # ❌ Invalid - missing minor version
```

**Solution:** We patched gym and built a fixed wheel that STEVE-1 now uses.

---

## Key Files

### Installation Script
```bash
/home/neo/STEVE-1/install_steve1_complete.sh
```
One-command installation (for future reinstalls or other machines)

### Patched Wheel
```bash
/home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl
```
Fixed gym wheel (reusable)

### Agent Scripts
```bash
/home/neo/STEVE-1/run_agent/
├── 1_gen_paper_videos.sh      # Generate paper demos
├── 2_gen_vid_for_text_prompt.sh  # Custom text prompts
└── 3_run_interactive_session.sh  # Interactive mode
```

---

## Common Commands

### Verify Installation
```bash
conda activate steve1
python -c "import torch, gym, steve1; print('✓ All working!')"
```

### Check CUDA
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### Reinstall (if needed)
```bash
cd /home/neo/STEVE-1
bash install_steve1_complete.sh
```

---

## Environment Details

- **Name:** steve1
- **Python:** 3.10.19
- **Location:** `/home/neo/miniconda3/envs/steve1`
- **CUDA:** 11.8
- **GPU:** NVIDIA GeForce RTX 5070

---

## Running on Headless Server

If no display is available:

```bash
# Install xvfb
sudo apt-get install xvfb

# Run with xvfb
xvfb-run python your_script.py
```

---

## Training (Advanced)

To train STEVE-1 from scratch:

```bash
cd /home/neo/STEVE-1

# 1. Generate dataset
bash train/1_generate_dataset.sh

# 2. Create split
bash train/2_create_sampling.sh

# 3. Train agent
bash train/3_train.sh

# 4. Train prior
bash train/4_train_prior.sh
```

Note: Training requires 100+ GPU hours.

---

## Need Help?

### Installation Issues
Read: `INSTALLATION_COMPLETE.md`

### Quick Reference
Read: `QUICK_START.md`

### Patch Details
Read: `GYM_PATCH_README.md`

### STEVE-1 Usage
Read: `README.md` (original documentation)

---

## References

- **Paper:** https://arxiv.org/abs/2306.00937
- **Code:** https://github.com/Shalev-Lifshitz/STEVE-1
- **Project Page:** https://sites.google.com/view/steve-1

---

## Next Steps

1. **Download weights:** `bash download_weights.sh`
2. **Run demos:** `bash run_agent/1_gen_paper_videos.sh`
3. **Experiment:** Try custom prompts with script 2
4. **Read paper:** Understand the methodology
5. **Modify code:** STEVE-1 is installed in editable mode

---

**Installation completed by:** Claude (AI DevOps Engineer)
**Date:** November 7, 2025
**Status:** ✅ Ready to use!

---

*Start with QUICK_START.md for immediate usage, or INSTALLATION_SUMMARY.md to understand what was done.*
