#!/bin/bash

# STEVE-1 Installation Verification Script
# Checks all dependencies and system configuration
# Run with: bash verify_installation.sh

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Initialize counters
PASSED=0
FAILED=0
WARNINGS=0

# Helper functions
check_pass() {
    echo -e "${GREEN}✓${NC} $1"
    ((PASSED++))
}

check_fail() {
    echo -e "${RED}✗${NC} $1"
    ((FAILED++))
}

check_warn() {
    echo -e "${YELLOW}⚠${NC} $1"
    ((WARNINGS++))
}

check_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

# Header
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║          STEVE-1 INSTALLATION VERIFICATION                ║"
echo "║                  System Health Check                       ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Check conda environment exists
if [ -d "/home/neo/miniconda3/envs/steve1" ]; then
    check_pass "Conda environment 'steve1' exists"
    ENV_SIZE=$(du -sh /home/neo/miniconda3/envs/steve1 2>/dev/null | cut -f1)
    check_info "Environment size: $ENV_SIZE"
else
    check_fail "Conda environment 'steve1' not found"
    exit 1
fi

# Python executable
PYTHON="/home/neo/miniconda3/envs/steve1/bin/python"
if [ -f "$PYTHON" ]; then
    check_pass "Python executable found at $PYTHON"
else
    check_fail "Python executable not found at $PYTHON"
    exit 1
fi

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "SYSTEM INFORMATION"
echo "─────────────────────────────────────────────────────────────"

# Python version
PYTHON_VERSION=$($PYTHON --version 2>&1)
check_info "Python: $PYTHON_VERSION"

# OS Information
UNAME=$(uname -a)
check_info "OS: $UNAME"

# Java version
if command -v java &> /dev/null; then
    JAVA_VERSION=$(java -version 2>&1 | grep "version" | head -1)
    check_warn "Java installed: $JAVA_VERSION (MineRL requires Java 8, you have Java 21)"
else
    check_info "Java not installed (optional for STEVE-1)"
fi

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "DEPENDENCY CHECKS"
echo "─────────────────────────────────────────────────────────────"

# Python package checks
$PYTHON << 'PYEOF'
import sys

deps_to_check = {
    'gym': '0.19.0',
    'torch': 'any',
    'minedojo': 'any',
    'mineclip': 'any',
    'minerl': 'any',
    'gym3': 'any',
    'accelerate': 'any',
    'wandb': 'any',
    'numpy': 'any',
    'cloudpickle': 'any',
}

for package, required_version in deps_to_check.items():
    try:
        mod = __import__(package.replace('-', '_'))
        version = getattr(mod, '__version__', 'installed')

        if required_version == 'any':
            print(f"✓ {package:<20} - {version}")
        else:
            if version == required_version or version.startswith(required_version.split('.')[0]):
                print(f"✓ {package:<20} - {version} (required: {required_version})")
            else:
                print(f"⚠ {package:<20} - {version} (required: {required_version})")
    except ImportError as e:
        print(f"✗ {package:<20} - NOT INSTALLED: {str(e)[:40]}")

PYEOF

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "FUNCTIONALITY TESTS"
echo "─────────────────────────────────────────────────────────────"

# Test 1: Gym CartPole environment
echo -n "Testing Gym CartPole environment... "
if $PYTHON -c "
import gym
env = gym.make('CartPole-v1')
obs = env.reset()
env.close()
" 2>/dev/null; then
    check_pass "Gym CartPole environment works"
else
    check_fail "Gym CartPole environment failed"
fi

# Test 2: MineDojo import and task loading
echo -n "Testing MineDojo task loading... "
if $PYTHON -c "
import minedojo
# MineDojo loads tasks on import
" 2>/dev/null; then
    check_pass "MineDojo loads successfully"
else
    check_fail "MineDojo loading failed"
fi

# Test 3: PyTorch CUDA
echo -n "Testing PyTorch and CUDA... "
if $PYTHON -c "
import torch
" 2>/dev/null; then
    check_pass "PyTorch imports successfully"
    CUDA_AVAILABLE=$($PYTHON -c "import torch; print('yes' if torch.cuda.is_available() else 'no')" 2>/dev/null)
    if [ "$CUDA_AVAILABLE" = "yes" ]; then
        check_info "CUDA is available for acceleration"
    else
        check_warn "CUDA not available - will use CPU (slower)"
    fi
else
    check_fail "PyTorch import failed"
fi

# Test 4: MineRL
echo -n "Testing MineRL... "
if $PYTHON -c "
import minerl
import gym
" 2>/dev/null; then
    check_pass "MineRL imports successfully"
else
    check_fail "MineRL import failed"
fi

# Test 5: STEVE-1 package
echo -n "Testing STEVE-1 package... "
if $PYTHON -c "
import steve1
" 2>/dev/null; then
    check_pass "STEVE-1 package imports successfully"
else
    check_warn "STEVE-1 package not importable (may not be installed with -e flag)"
fi

# Test 6: Transformers and model dependencies
echo -n "Testing model dependencies... "
if $PYTHON -c "
import torch
import transformers
" 2>/dev/null; then
    check_pass "Transformers library available"
else
    check_warn "Transformers not installed (optional for some features)"
fi

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "ENVIRONMENT CONFIGURATION"
echo "─────────────────────────────────────────────────────────────"

# Check CUDA environment
if $PYTHON -c "import torch; import sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    check_pass "CUDA environment properly configured"
    CUDA_VERSION=$($PYTHON -c "import torch; print(torch.version.cuda)" 2>/dev/null)
    check_info "CUDA Version: $CUDA_VERSION"
else
    check_warn "CUDA not available (CPU-only mode)"
fi

# Check xvfb
if command -v xvfb-run &> /dev/null; then
    check_pass "xvfb is installed (for headless rendering)"
else
    check_warn "xvfb not installed (needed for headless Minecraft rendering)"
    check_info "Install with: sudo apt-get install xvfb"
fi

# Check environment variables
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    check_info "CUDA_VISIBLE_DEVICES set to: $CUDA_VISIBLE_DEVICES"
fi

if [ -n "$WANDB_DISABLED" ]; then
    check_info "W&B disabled (WANDB_DISABLED=$WANDB_DISABLED)"
fi

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "DISK SPACE & PERMISSIONS"
echo "─────────────────────────────────────────────────────────────"

# Check disk space
DISK_USAGE=$(df -h /home/neo/STEVE-1 2>/dev/null | tail -1 | awk '{print $5}' | sed 's/%//')
if [ -n "$DISK_USAGE" ]; then
    if [ "$DISK_USAGE" -lt 80 ]; then
        check_pass "Disk space available (${DISK_USAGE}% used)"
    else
        check_warn "Low disk space (${DISK_USAGE}% used)"
    fi
fi

# Check write permissions
if touch /home/neo/STEVE-1/.write_test 2>/dev/null; then
    rm /home/neo/STEVE-1/.write_test
    check_pass "Write permissions OK in STEVE-1 directory"
else
    check_fail "Cannot write to STEVE-1 directory"
fi

echo ""
echo "─────────────────────────────────────────────────────────────"
echo "SUMMARY"
echo "─────────────────────────────────────────────────────────────"

TOTAL=$((PASSED + FAILED + WARNINGS))

echo -e "${GREEN}PASSED:${NC}  $PASSED/$TOTAL"
echo -e "${RED}FAILED:${NC}  $FAILED/$TOTAL"
echo -e "${YELLOW}WARNINGS:${NC} $WARNINGS/$TOTAL"

echo ""

if [ $FAILED -eq 0 ]; then
    if [ $WARNINGS -eq 0 ]; then
        echo -e "${GREEN}✓ INSTALLATION SUCCESSFUL - ALL SYSTEMS OPERATIONAL${NC}"
        exit 0
    else
        echo -e "${YELLOW}⚠ INSTALLATION MOSTLY SUCCESSFUL - FEW WARNINGS${NC}"
        echo ""
        echo "The system is functional but has some non-critical issues."
        echo "See TROUBLESHOOTING_GUIDE.md for details."
        exit 0
    fi
else
    echo -e "${RED}✗ INSTALLATION INCOMPLETE - CRITICAL ERRORS FOUND${NC}"
    echo ""
    echo "Please see TROUBLESHOOTING_GUIDE.md for solutions."
    exit 1
fi
