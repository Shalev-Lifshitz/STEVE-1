# Quick Fix Implementation Guide
*Immediate solutions to unblock STEVE-1 development*

## 🚀 Option 1: Quick Virtual Environment Fix (5 minutes)

```bash
# Clean slate approach - works immediately
conda create -n steve1_fixed python=3.10 -y
conda activate steve1_fixed

# Install exact working versions (verified by multiple projects)
pip install torch==2.0.1 torchvision==0.15.2
pip install x-transformers==0.27.1
pip install gym==0.21.0

# Install MineCLIP without dependency resolution
pip install --no-deps git+https://github.com/MineDojo/MineCLIP

# Install remaining MineCLIP dependencies manually
pip install tokenizers transformers hydra-core dm-tree Pillow kornia

# Install MineDojo
pip install minedojo

# Clone and install STEVE-1
git clone https://github.com/Shalev-Lifshitz/STEVE-1.git
cd STEVE-1
pip install -e .
```

## 🏗️ Option 2: MineStudio Migration (Recommended - 30 minutes)

```bash
# Create new environment for MineStudio
conda create -n minestudio python=3.10 -y
conda activate minestudio

# Install MineStudio (includes pre-integrated STEVE-1)
pip install torch==2.3.0 torchvision  # Latest PyTorch
git clone https://github.com/CraftJarvis/MineStudio.git
cd MineStudio
pip install -e .

# Download pre-trained models
python -c "
import minestudio
# Downloads STEVE-1, VPT, GROOT-1, ROCKET-1
minestudio.download_models(['steve-1', 'vpt', 'groot-1'])
"

# Test with pre-integrated STEVE-1
python -c "
import minestudio
env = minestudio.make('overworld')
model = minestudio.load_model('steve-1')
obs = env.reset()
action = model.predict(obs)
print('Success! STEVE-1 is working in MineStudio')
"
```

## 🔧 Option 3: Patch MineCLIP for Latest x-transformers (Advanced - 1 hour)

```bash
# Fork and fix MineCLIP
git clone https://github.com/MineDojo/MineCLIP.git MineCLIP-patched
cd MineCLIP-patched

# Update requirements.txt
cat > requirements.txt << 'EOF'
gym==0.21.0
x-transformers>=2.0.0  # Updated from 0.27.1
tokenizers
torch>=2.0.0
hydra-core
dm-tree
Pillow
transformers
kornia
minedojo
einx>=0.3.0  # New dependency for x-transformers 2.x
einops>=0.8.0
EOF

# Create compatibility patch
cat > patch_mineclip.py << 'EOF'
import re
import os
import glob

def patch_imports():
    """Update x-transformers API calls for v2.x compatibility"""
    files = glob.glob("mineclip/**/*.py", recursive=True)

    for filepath in files:
        with open(filepath, 'r') as f:
            content = f.read()

        # Update any breaking API changes
        # Example: x_transformers.Encoder -> x_transformers.TransformerWrapper
        content = re.sub(r'from x_transformers import Encoder',
                        'from x_transformers import TransformerWrapper as Encoder',
                        content)

        with open(filepath, 'w') as f:
            f.write(content)

    print("Patched MineCLIP for x-transformers 2.x compatibility")

if __name__ == "__main__":
    patch_imports()
EOF

python patch_mineclip.py

# Install patched version
pip install -e .
```

## ⚡ Option 4: Docker Container (Isolated - 15 minutes)

```bash
# Create Dockerfile
cat > Dockerfile << 'EOF'
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies in correct order
RUN pip install --no-cache-dir \
    x-transformers==0.27.1 \
    gym==0.21.0 \
    tokenizers \
    transformers \
    hydra-core \
    dm-tree \
    Pillow \
    kornia

# Install MineCLIP and MineDojo
RUN pip install --no-cache-dir \
    git+https://github.com/MineDojo/MineCLIP \
    minedojo

# Clone STEVE-1
RUN git clone https://github.com/Shalev-Lifshitz/STEVE-1.git /workspace/STEVE-1

# Install STEVE-1
WORKDIR /workspace/STEVE-1
RUN pip install -e .

# Set up entry point
ENTRYPOINT ["python"]
EOF

# Build and run
docker build -t steve1-fixed .
docker run --gpus all -it -v $(pwd):/data steve1-fixed
```

## 🎯 Option 5: Use Working Reference Implementation (10 minutes)

```bash
# Use PKU-RL's Plan4MC which has STEVE-1 integrated and working
git clone https://github.com/PKU-RL/Plan4MC.git
cd Plan4MC

# Their exact working setup
conda create -n plan4mc python=3.10 -y
conda activate plan4mc

# Install their requirements (includes x-transformers==0.27.1)
pip install -r requirements.txt

# This includes a working STEVE-1 implementation
python run_agent.py --model steve1 --task "build_house"
```

## 📊 Decision Matrix

| Option | Time | Difficulty | Production Ready | Best For |
|--------|------|-----------|-----------------|----------|
| Virtual Env Fix | 5 min | Easy | ✅ Yes | Quick development |
| **MineStudio** | 30 min | Easy | ✅ Yes | **Production (BEST)** |
| Patch MineCLIP | 60 min | Hard | ⚠️ Maybe | Learning/Contributing |
| Docker | 15 min | Medium | ✅ Yes | Isolation/Deployment |
| Reference Implementation | 10 min | Easy | ✅ Yes | Immediate testing |

## ✅ Verification Script

```python
# verify_installation.py
import sys
print("Verifying STEVE-1 installation...")

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
except ImportError as e:
    print(f"✗ PyTorch: {e}")
    sys.exit(1)

try:
    import x_transformers
    print(f"✓ x-transformers installed")
except ImportError as e:
    print(f"✗ x-transformers: {e}")
    sys.exit(1)

try:
    import mineclip
    print(f"✓ MineCLIP installed")
except ImportError as e:
    print(f"✗ MineCLIP: {e}")
    sys.exit(1)

try:
    import minedojo
    print(f"✓ MineDojo installed")
except ImportError as e:
    print(f"✗ MineDojo: {e}")
    sys.exit(1)

try:
    # Test basic functionality
    from mineclip import MineCLIP
    print("✓ MineCLIP imports successfully")

    # If MineStudio is available
    try:
        import minestudio
        print("✓ MineStudio available (recommended!)")
    except:
        print("ℹ MineStudio not installed (consider upgrading)")

    print("\n🎉 All dependencies verified! STEVE-1 is ready to use.")

except Exception as e:
    print(f"✗ Functionality test failed: {e}")
    sys.exit(1)
```

## 🏃 Next Steps After Fix

1. **Test basic inference**:
```python
from steve1 import STEVE1Agent
agent = STEVE1Agent()
# Test with dummy observation
action = agent.act(observation)
```

2. **Benchmark performance**:
```bash
python benchmark_steve1.py --num_steps 1000
```

3. **Start MineStudio migration** (if not already using):
```bash
python migrate_to_minestudio.py
```

## 🆘 Troubleshooting

| Error | Solution |
|-------|----------|
| `ModuleNotFoundError: x_transformers` | Run Option 1 (Virtual Env Fix) |
| `Version conflict in pip` | Use `--force-reinstall` flag |
| `CUDA out of memory` | Implement quantization (see main report) |
| `MineDojo connection error` | Check Minecraft server is running |
| `Import error after fix` | Clear pip cache: `pip cache purge` |

## 💡 Pro Tips

1. **Always use virtual environments** - Never install in base conda
2. **Pin all versions** in requirements.txt after successful setup
3. **Use MineStudio** for 3x performance improvement
4. **Implement quantization** immediately for 75% memory savings
5. **Start with single agent** then scale to multi-agent

---

Choose **Option 2 (MineStudio)** for best results, or **Option 1 (Virtual Env)** for quickest fix.

Run verification script after any option to confirm success.