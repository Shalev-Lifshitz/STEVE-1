#!/bin/bash

# Comprehensive Health Check for STEVE-1 Minecraft Server
# Validates all system requirements and dependencies

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$SERVER_DIR/logs"
STEVE1_ROOT="/home/neo/STEVE-1"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

# Counters
CHECKS_PASSED=0
CHECKS_FAILED=0
CHECKS_WARNING=0
TOTAL_CHECKS=0

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}STEVE-1 Server Health Check${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Function to print check result
check_result() {
    local name="$1"
    local status="$2"
    local message="$3"

    TOTAL_CHECKS=$((TOTAL_CHECKS + 1))

    printf "%-40s " "$name:"

    if [ "$status" == "pass" ]; then
        echo -e "${GREEN}✓ PASS${NC}"
        CHECKS_PASSED=$((CHECKS_PASSED + 1))
    elif [ "$status" == "warn" ]; then
        echo -e "${YELLOW}⚠ WARNING${NC}"
        CHECKS_WARNING=$((CHECKS_WARNING + 1))
    else
        echo -e "${RED}✗ FAIL${NC}"
        CHECKS_FAILED=$((CHECKS_FAILED + 1))
    fi

    if [ -n "$message" ]; then
        echo "  → $message"
    fi
}

echo "System Requirements:"
echo ""

# Check xvfb
if command -v xvfb-run &> /dev/null; then
    XVFB_PATH=$(which xvfb-run)
    check_result "xvfb installation" "pass" "$XVFB_PATH"
else
    check_result "xvfb installation" "fail" "Install with: sudo apt-get install -y xvfb"
fi

# Check Java
if command -v java &> /dev/null; then
    JAVA_VERSION=$(java -version 2>&1 | head -n 1 | cut -d'"' -f2)
    check_result "Java installation" "pass" "Version $JAVA_VERSION"
else
    check_result "Java installation" "fail" "Java is required for MineRL"
fi

# Check Python
if command -v python &> /dev/null; then
    PYTHON_VERSION=$(python --version 2>&1 | cut -d' ' -f2)
    check_result "Python installation" "pass" "Version $PYTHON_VERSION"
else
    check_result "Python installation" "fail" "Python 3.10+ required"
fi

# Check conda
if command -v conda &> /dev/null; then
    check_result "Conda installation" "pass"
else
    check_result "Conda installation" "warn" "Conda not found in PATH"
fi

# Check nvidia-smi
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    check_result "NVIDIA GPU" "pass" "$GPU_NAME"
else
    check_result "NVIDIA GPU" "warn" "GPU not detected (CPU mode available)"
fi

echo ""
echo "Conda Environment:"
echo ""

# Check steve1 environment
if [[ "$CONDA_DEFAULT_ENV" == "steve1" ]]; then
    check_result "steve1 environment active" "pass"
else
    check_result "steve1 environment active" "warn" "Activate with: conda activate steve1"
fi

# Check Python packages (if steve1 is active or we can activate it)
if [[ "$CONDA_DEFAULT_ENV" == "steve1" ]] || (source ~/miniconda3/etc/profile.d/conda.sh && conda activate steve1 2>/dev/null); then
    # Check gym
    if python -c "import gym" 2>/dev/null; then
        GYM_VERSION=$(python -c "import gym; print(gym.__version__)" 2>/dev/null || echo "unknown")
        check_result "gym package" "pass" "Version $GYM_VERSION"
    else
        check_result "gym package" "fail" "Install with: pip install gym==0.19"
    fi

    # Check torch
    if python -c "import torch" 2>/dev/null; then
        TORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null)
        CUDA_AVAILABLE=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null)
        if [ "$CUDA_AVAILABLE" == "True" ]; then
            check_result "torch package" "pass" "Version $TORCH_VERSION (CUDA enabled)"
        else
            check_result "torch package" "warn" "Version $TORCH_VERSION (CPU only)"
        fi
    else
        check_result "torch package" "fail" "Install with: pip install torch"
    fi

    # Check minedojo
    if python -c "import minedojo" 2>/dev/null; then
        check_result "minedojo package" "pass"
    else
        check_result "minedojo package" "fail" "Install with: pip install minedojo"
    fi

    # Check minerl
    if python -c "import minerl" 2>/dev/null; then
        check_result "minerl package" "pass"
    else
        check_result "minerl package" "fail" "Install with: pip install git+https://github.com/minerllabs/minerl@v1.0.1"
    fi

    # Check mineclip
    if python -c "import mineclip" 2>/dev/null; then
        check_result "mineclip package" "pass"
    else
        check_result "mineclip package" "fail" "Install with: pip install git+https://github.com/MineDojo/MineCLIP"
    fi

    # Check steve1
    if python -c "import steve1" 2>/dev/null; then
        check_result "steve1 package" "pass"
    else
        check_result "steve1 package" "warn" "Install with: cd /home/neo/STEVE-1 && pip install -e ."
    fi
fi

echo ""
echo "Server Status:"
echo ""

# Check if Xvfb is running
if pgrep -f "Xvfb.*:99" > /dev/null; then
    XVFB_PID=$(pgrep -f "Xvfb.*:99" | head -1)
    check_result "Xvfb display server" "pass" "Running (PID: $XVFB_PID)"
else
    check_result "Xvfb display server" "warn" "Not running (start with: bash $SCRIPT_DIR/start_server.sh)"
fi

# Check DISPLAY variable
if [ -n "$DISPLAY" ]; then
    check_result "DISPLAY environment" "pass" "$DISPLAY"
else
    check_result "DISPLAY environment" "warn" "Not set (will be set when server starts)"
fi

# Check for running Minecraft processes
MINECRAFT_COUNT=$(pgrep -f "minecraft" | wc -l)
if [ $MINECRAFT_COUNT -gt 0 ]; then
    check_result "Minecraft processes" "pass" "$MINECRAFT_COUNT active"
else
    check_result "Minecraft processes" "warn" "None (normal if no agents running)"
fi

echo ""
echo "File System:"
echo ""

# Check STEVE-1 directory
if [ -d "$STEVE1_ROOT" ]; then
    check_result "STEVE-1 directory" "pass" "$STEVE1_ROOT"
else
    check_result "STEVE-1 directory" "fail" "Directory not found"
fi

# Check weights directory
if [ -d "$STEVE1_ROOT/data/weights" ]; then
    check_result "Weights directory" "pass"
else
    check_result "Weights directory" "warn" "Download weights with: bash $STEVE1_ROOT/download_weights.sh"
fi

# Check VPT weights
if [ -f "$STEVE1_ROOT/data/weights/vpt/2x.model" ]; then
    SIZE=$(du -h "$STEVE1_ROOT/data/weights/vpt/2x.model" | cut -f1)
    check_result "VPT model weights" "pass" "$SIZE"
else
    check_result "VPT model weights" "warn" "Not found (downloading or not yet downloaded)"
fi

# Check STEVE-1 weights
if [ -f "$STEVE1_ROOT/data/weights/steve1/steve1.weights" ]; then
    SIZE=$(du -h "$STEVE1_ROOT/data/weights/steve1/steve1.weights" | cut -f1)
    check_result "STEVE-1 weights" "pass" "$SIZE"
else
    check_result "STEVE-1 weights" "warn" "Not found (downloading or not yet downloaded)"
fi

# Check prior weights
if [ -f "$STEVE1_ROOT/data/weights/steve1/steve1_prior.pt" ]; then
    SIZE=$(du -h "$STEVE1_ROOT/data/weights/steve1/steve1_prior.pt" | cut -f1)
    check_result "STEVE-1 prior weights" "pass" "$SIZE"
else
    check_result "STEVE-1 prior weights" "warn" "Not found (downloading or not yet downloaded)"
fi

# Check log directory
if [ -d "$LOG_DIR" ]; then
    check_result "Log directory" "pass" "$LOG_DIR"
else
    check_result "Log directory" "warn" "Will be created on server start"
fi

# Check video output directory
if [ -d "$STEVE1_ROOT/data/generated_videos" ]; then
    check_result "Video output directory" "pass"
else
    check_result "Video output directory" "warn" "Will be created when agent runs"
fi

echo ""
echo "Resource Availability:"
echo ""

# Check available memory
if command -v free &> /dev/null; then
    MEM_AVAILABLE=$(free -g | awk 'NR==2{print $7}')
    if [ $MEM_AVAILABLE -ge 8 ]; then
        check_result "Available RAM" "pass" "${MEM_AVAILABLE}GB available"
    elif [ $MEM_AVAILABLE -ge 4 ]; then
        check_result "Available RAM" "warn" "${MEM_AVAILABLE}GB available (8GB+ recommended)"
    else
        check_result "Available RAM" "fail" "${MEM_AVAILABLE}GB available (insufficient for STEVE-1)"
    fi
else
    check_result "Available RAM" "warn" "Cannot determine"
fi

# Check available GPU memory
if command -v nvidia-smi &> /dev/null; then
    GPU_MEM_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "$GPU_MEM_FREE" ]; then
        GPU_MEM_FREE_GB=$((GPU_MEM_FREE / 1024))
        if [ $GPU_MEM_FREE_GB -ge 8 ]; then
            check_result "Available GPU memory" "pass" "${GPU_MEM_FREE_GB}GB available"
        elif [ $GPU_MEM_FREE_GB -ge 4 ]; then
            check_result "Available GPU memory" "warn" "${GPU_MEM_FREE_GB}GB available (8GB+ recommended)"
        else
            check_result "Available GPU memory" "fail" "${GPU_MEM_FREE_GB}GB available (insufficient for STEVE-1)"
        fi
    fi
else
    check_result "Available GPU memory" "warn" "No GPU detected"
fi

# Check disk space
DISK_AVAILABLE=$(df -BG "$STEVE1_ROOT" | awk 'NR==2{print $4}' | sed 's/G//')
if [ $DISK_AVAILABLE -ge 20 ]; then
    check_result "Disk space" "pass" "${DISK_AVAILABLE}GB available"
elif [ $DISK_AVAILABLE -ge 10 ]; then
    check_result "Disk space" "warn" "${DISK_AVAILABLE}GB available (20GB+ recommended)"
else
    check_result "Disk space" "fail" "${DISK_AVAILABLE}GB available (insufficient for weights and videos)"
fi

echo ""
echo -e "${BLUE}========================================${NC}"
echo "Health Check Summary:"
echo ""
echo -e "  ${GREEN}Passed:${NC}   $CHECKS_PASSED"
echo -e "  ${YELLOW}Warnings:${NC} $CHECKS_WARNING"
echo -e "  ${RED}Failed:${NC}   $CHECKS_FAILED"
echo -e "  Total:    $TOTAL_CHECKS"
echo ""

# Overall health status
if [ $CHECKS_FAILED -eq 0 ] && [ $CHECKS_WARNING -eq 0 ]; then
    echo -e "Overall Status: ${GREEN}EXCELLENT${NC}"
    echo ""
    echo "All checks passed! Server is ready for STEVE-1 agent testing."
elif [ $CHECKS_FAILED -eq 0 ]; then
    echo -e "Overall Status: ${YELLOW}GOOD${NC}"
    echo ""
    echo "Server is operational with minor warnings."
    echo "Review warnings above for optimization recommendations."
elif [ $CHECKS_FAILED -le 2 ]; then
    echo -e "Overall Status: ${YELLOW}NEEDS ATTENTION${NC}"
    echo ""
    echo "Server has some issues that should be addressed."
    echo "Review failed checks above and take corrective action."
else
    echo -e "Overall Status: ${RED}CRITICAL${NC}"
    echo ""
    echo "Server has critical issues that must be resolved."
    echo "Address failed checks before running STEVE-1 agents."
fi

echo -e "${BLUE}========================================${NC}"
echo ""

# Exit with appropriate code
if [ $CHECKS_FAILED -eq 0 ]; then
    exit 0
else
    exit 1
fi
