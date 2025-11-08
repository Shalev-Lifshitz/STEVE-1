# Dependency Resolution Strategy
## STEVE-1 Production Readiness

**Document ID:** STEVE1-DEP-2025-11-07
**Status:** CRITICAL ACTION REQUIRED
**Owner:** CTO / Platform Engineering

---

## Executive Summary

The STEVE-1 system has **1 critical blocking issue** preventing execution: incomplete MineCLIP installation. The x-transformers version (0.27.1) is correct, but the MineCLIP package is missing the `utils` module.

**Immediate Action Required:** Fix MineCLIP installation (4 hours estimated)

---

## Critical Blocker: MineCLIP Installation

### Problem Statement

```
ModuleNotFoundError: No module named 'mineclip.utils'
```

The MineCLIP package at `/home/neo/MineCLIP/mineclip/` is incomplete. The package imports `mineclip.utils` in `base.py`, but this module is missing from the installation.

### Root Cause Analysis

1. **Incomplete pip install** - The MineCLIP package may not have been installed with all required files
2. **Missing dependencies** - The utils module might be in a separate package
3. **Source installation issue** - If installed from source, some files may not have been copied

### Resolution Steps (Execute Immediately)

```bash
# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

# Check MineCLIP structure
ls -la /home/neo/MineCLIP/mineclip/mineclip/
ls -la /home/neo/MineCLIP/mineclip/

# Option 1: Reinstall from pip (if package exists)
pip uninstall mineclip -y
pip install mineclip

# Option 2: Reinstall from source (recommended)
cd /home/neo/MineCLIP
git status  # Check if this is a git repo
git pull    # Update if needed

# Check for utils module
find . -name "utils.py" -o -name "utils" -type d

# If utils exists elsewhere, install properly
pip uninstall mineclip -y
pip install -e .

# Option 3: Check original MineCLIP repository
# Navigate to https://github.com/MineDojo/MineCLIP
# Compare local structure with repo structure
# Download missing files if needed

# Verify installation
python -c "import mineclip.utils as U; print('Success')"
python -c "from mineclip import MineCLIP; print('MineCLIP import successful')"

# Full system test
cd /home/neo/STEVE-1
python test_wrapper_simple.py
```

### Success Criteria

- [ ] `import mineclip.utils` succeeds without error
- [ ] `from mineclip import MineCLIP` succeeds
- [ ] MineCLIP can load model checkpoint
- [ ] Can encode text with MineCLIP
- [ ] test_wrapper_simple.py runs without import errors

### Estimated Time

- **Investigation:** 1 hour
- **Fix Implementation:** 2 hours
- **Testing & Verification:** 1 hour
- **Total:** 4 hours

---

## Dependency Inventory

### Current Environment: `steve1`

**Python:** 3.10
**Location:** `/home/neo/miniconda3/envs/steve1`

### Verified Installed Packages

| Package | Version | Status | Notes |
|---------|---------|--------|-------|
| torch | 2.10.0.dev20251107+cu128 | ⚠️ NIGHTLY | Required for RTX 5070 sm_120 |
| torchvision | 0.25.0.dev20251107+cu128 | ⚠️ NIGHTLY | Matches torch |
| torchaudio | 2.10.0.dev20251107+cu128 | ⚠️ NIGHTLY | Matches torch |
| transformers | 4.57.1 | ✅ STABLE | Latest stable |
| x-transformers | 0.27.1 | ✅ CORRECT | Required for MineCLIP |
| minedojo | 0.1 | ⚠️ INCOMPLETE | Missing utils module |

### Dependency Configuration Files

**Primary:** `/home/neo/STEVE-1/pyproject.toml`
- Modern PEP 621 format
- Well-structured with optional dependencies
- Comprehensive dev tools specified

**Secondary:** `/home/neo/STEVE-1/setup.py`
- Basic setup (legacy)
- Should defer to pyproject.toml

---

## PyTorch Nightly Strategy

### Current Situation

Using PyTorch 2.10.0.dev nightly builds for RTX 5070 sm_120 CUDA architecture support.

### Risks

1. **API Instability:** Nightly builds may introduce breaking changes
2. **Debugging Difficulty:** Less community support for nightly issues
3. **Reproducibility:** Nightly builds change daily
4. **Performance:** Unoptimized code paths may exist

### Mitigation Strategy

```bash
# Pin exact nightly version for reproducibility
pip install torch==2.10.0.dev20251107+cu128 \
            torchvision==0.25.0.dev20251107+cu128 \
            torchaudio==2.10.0.dev20251107+cu128 \
            --index-url https://download.pytorch.org/whl/nightly/cu128

# Create requirements-lock.txt with exact versions
pip freeze > requirements-lock.txt

# Test thoroughly before any updates
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, cuDNN: {torch.backends.cudnn.version()}')"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

### Migration Plan to Stable

**Monitor:** PyTorch 2.10.0 stable release (expected Q1 2025)

**When stable released:**
1. Create test branch
2. Install stable PyTorch
3. Run full test suite
4. Run performance benchmarks
5. Compare results with nightly
6. If all tests pass: merge to main
7. If issues: document and decide on timeline

---

## Version Pinning Strategy

### Production Deployment

Create `requirements-prod.txt` with exact versions:

```txt
# Core ML Framework (pinned exact for reproducibility)
torch==2.10.0.dev20251107+cu128
torchvision==0.25.0.dev20251107+cu128
torchaudio==2.10.0.dev20251107+cu128

# Transformers (pin major.minor)
transformers>=4.57.0,<4.58.0
x-transformers==0.27.1

# Computer Vision (pin minor)
opencv-python>=4.8.0,<4.9.0
Pillow>=10.0.0,<11.0.0

# Numpy (pin to 1.x for compatibility)
numpy>=1.24.0,<2.0

# Gymnasium (pin minor)
gymnasium>=0.29.0,<0.30.0

# Training (pin minor)
accelerate>=0.34.0,<0.35.0

# Experiment Tracking (pin major)
wandb>=0.16.0,<0.17.0

# Utilities (pin major only)
tqdm>=4.66.0
gdown>=5.0.0
attrs>=23.0.0
```

### Development Environment

Use `pyproject.toml` with ranges for flexibility:

```toml
[project]
dependencies = [
    "torch>=2.0.0",
    "transformers>=4.35.0",
    # ... as currently specified
]
```

### Testing Environment

Use same versions as production for consistency:

```bash
pip install -r requirements-prod.txt
pip install -e ".[dev]"  # Add dev tools
```

---

## Dependency Update Strategy

### Automated Monitoring

**Option 1: Dependabot (GitHub)**

Create `.github/dependabot.yml`:

```yaml
version: 2
updates:
  - package-ecosystem: "pip"
    directory: "/"
    schedule:
      interval: "weekly"
    open-pull-requests-limit: 10
    labels:
      - "dependencies"
    reviewers:
      - "platform-team"
```

**Option 2: Renovate (more configurable)**

Create `renovate.json`:

```json
{
  "extends": ["config:base"],
  "packageRules": [
    {
      "matchPackagePatterns": ["torch", "transformers"],
      "groupName": "ML frameworks",
      "schedule": ["before 9am on Monday"]
    }
  ]
}
```

### Update Testing Workflow

1. **Automated PR Creation:** Dependabot/Renovate creates PR
2. **CI Tests Run:** GitHub Actions runs full test suite
3. **Performance Benchmarks:** Automated benchmark comparison
4. **Review Required:** Human reviews breaking changes
5. **Merge Decision:** Based on test results and review

---

## Conda Environment Management

### Export Current Environment

```bash
# Export for exact reproduction
conda env export --name steve1 > environment-exact.yml

# Export cross-platform (no builds)
conda env export --name steve1 --no-builds > environment.yml

# Export from history (minimal, most portable)
conda env export --name steve1 --from-history > environment-minimal.yml
```

### Recommended Structure

```
steve1/
├── environment.yml           # Conda packages only
├── requirements.txt          # Pip packages (from pyproject.toml)
├── requirements-prod.txt     # Exact pinned versions for production
├── requirements-dev.txt      # Development tools
└── pyproject.toml           # Source of truth for package metadata
```

### Environment Recreation

```bash
# Method 1: From environment.yml (conda packages + pip)
conda env create -f environment.yml

# Method 2: Conda + pip separately (recommended)
conda create -n steve1 python=3.10
conda activate steve1
conda install cuda-toolkit=12.8 -c nvidia  # If needed
pip install -e .

# Method 3: Production exact reproduction
conda create -n steve1 python=3.10
conda activate steve1
pip install -r requirements-prod.txt
pip install -e . --no-deps
```

---

## Dependency Security

### Current Issues

1. **API Keys in .env files** - Risk: accidental commit
2. **No dependency scanning** - Risk: vulnerable packages
3. **No secrets management** - Risk: credential exposure

### Immediate Actions

```bash
# 1. Ensure .env in .gitignore
echo ".env" >> .gitignore
echo ".env.*" >> .gitignore
echo "!.env.example" >> .gitignore

# 2. Create .env.example template
cat > .env.example << 'EOF'
# Model Server Endpoints
HERMES_ENDPOINT=http://localhost:8084
NEMOTRON_ENDPOINT=http://localhost:8083
CELESTE_ENDPOINT=http://localhost:8086

# Optional: External APIs (if needed)
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-...

# Model Paths (override defaults)
# VPT_MODEL_PATH=/path/to/vpt.model
# STEVE1_WEIGHTS_PATH=/path/to/steve1.weights
EOF

# 3. Set up dependency scanning
pip install safety
safety check --json > security-report.json
```

### GitHub Security

**Enable in Repository Settings:**
- ✅ Dependabot alerts
- ✅ Dependabot security updates
- ✅ Secret scanning
- ✅ Code scanning (CodeQL)

### Secrets Management (Future)

**Options:**
1. **Development:** python-dotenv (current)
2. **Production:** HashiCorp Vault, AWS Secrets Manager, Azure Key Vault
3. **Kubernetes:** Sealed Secrets, External Secrets Operator

---

## Testing Strategy

### Dependency Tests

Create `tests/test_dependencies.py`:

```python
"""Test that all dependencies are correctly installed and functional."""

import pytest


def test_pytorch_cuda():
    """Verify PyTorch with CUDA support."""
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    assert torch.cuda.device_count() > 0, "No CUDA devices"
    # Test RTX 5070 (sm_120) support
    assert torch.cuda.get_device_capability(0) >= (8, 0), "Insufficient compute capability"


def test_transformers():
    """Verify transformers library."""
    from transformers import AutoTokenizer
    # Quick test with small model
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    assert tokenizer is not None


def test_x_transformers():
    """Verify x-transformers with specific imports."""
    from x_transformers.x_transformers import ContinuousTransformerWrapper, Encoder
    assert ContinuousTransformerWrapper is not None
    assert Encoder is not None


def test_mineclip():
    """Verify MineCLIP installation (CRITICAL TEST)."""
    import mineclip.utils as U  # This was failing
    from mineclip import MineCLIP
    assert U is not None
    assert MineCLIP is not None


def test_minedojo():
    """Verify MineDojo installation."""
    import minedojo
    assert minedojo is not None


def test_opencv():
    """Verify OpenCV installation."""
    import cv2
    assert cv2.__version__ is not None


def test_numpy_compatibility():
    """Verify numpy version and compatibility."""
    import numpy as np
    assert np.__version__.startswith("1."), "Numpy 2.x not yet supported"
```

### Run Tests

```bash
# Run dependency tests
pytest tests/test_dependencies.py -v

# Run full test suite
pytest tests/ -v --tb=short

# Run with coverage
pytest tests/ --cov=steve1 --cov-report=html
```

---

## Immediate Execution Checklist

### Phase 1: Critical Fix (Today)

- [ ] Fix MineCLIP installation (4 hours)
- [ ] Verify all imports work
- [ ] Run test_wrapper_simple.py successfully
- [ ] Document exact steps taken

### Phase 2: Stabilization (This Week)

- [ ] Pin exact PyTorch nightly version in requirements-prod.txt
- [ ] Create dependency test suite
- [ ] Run full pytest suite, document failures
- [ ] Set up .env.example, ensure .env in .gitignore
- [ ] Enable GitHub security features

### Phase 3: Production Prep (Next Sprint)

- [ ] Set up Dependabot/Renovate
- [ ] Create automated dependency update testing workflow
- [ ] Document dependency update process
- [ ] Plan migration to PyTorch stable when available

---

## Commands Reference

### Quick Diagnostics

```bash
# Check Python environment
which python
python --version

# Check installed packages
pip list | grep -E "(torch|transformers|mineclip|minedojo)"

# Test imports
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "from mineclip import MineCLIP; print('MineCLIP OK')"
python -c "import minedojo; print('MineDojo OK')"

# Test GPU
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU\"}')"

# Full system test
cd /home/neo/STEVE-1
python test_wrapper_simple.py
```

### Installation Commands

```bash
# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

# Install from pyproject.toml
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Install with all optional dependencies
pip install -e ".[all]"

# Install exact versions (production)
pip install -r requirements-prod.txt
```

---

## Success Metrics

### Immediate (Week 1)
- ✅ MineCLIP loads successfully
- ✅ All core imports work
- ✅ test_wrapper_simple.py runs end-to-end
- ✅ 70%+ of pytest suite passes

### Short-term (Month 1)
- 📊 100% of tests passing
- 📊 Dependency updates automated
- 📊 Security scanning integrated
- 📊 No secrets in repository

### Long-term (Quarter 1)
- 🎯 Migrated to PyTorch 2.10 stable
- 🎯 Zero critical security vulnerabilities
- 🎯 Automated dependency update workflow operational
- 🎯 Comprehensive dependency documentation

---

**Document Status:** READY FOR EXECUTION
**Next Review:** After Critical Fix Completion
**Owner:** Platform Engineering Team
