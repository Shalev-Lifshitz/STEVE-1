#!/bin/bash
#
# STEVE-1 Production Deployment Script
# Single-command deployment with health checks and validation
#

set -e  # Exit on error
set -u  # Exit on undefined variable

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$PROJECT_ROOT/logs"
CONDA_ENV="steve1"
HEALTH_CHECK_TIMEOUT=300

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Create log directory
mkdir -p "$LOG_DIR"

# Deployment log
DEPLOY_LOG="$LOG_DIR/deployment_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$DEPLOY_LOG")
exec 2>&1

echo "==============================================="
echo "  STEVE-1 Production Deployment"
echo "  Started: $(date)"
echo "==============================================="
echo ""

# Step 1: Pre-flight checks
log_info "Running pre-flight checks..."

if ! command -v conda &> /dev/null; then
    log_error "conda not found in PATH"
    exit 1
fi

# Check if conda environment exists
if ! conda env list | grep -q "^${CONDA_ENV}\s"; then
    log_error "Conda environment '${CONDA_ENV}' not found"
    log_info "Create it with: conda env create -f environment.yml"
    exit 1
fi

log_success "Pre-flight checks passed"

# Step 2: Activate environment and verify
log_info "Activating conda environment: ${CONDA_ENV}"

# Source conda
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

if [ "$CONDA_DEFAULT_ENV" != "${CONDA_ENV}" ]; then
    log_error "Failed to activate conda environment"
    exit 1
fi

log_success "Environment activated: ${CONDA_ENV}"

# Step 3: Verify Python and dependencies
log_info "Verifying Python installation..."

PYTHON_VERSION=$(python --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
log_info "Python version: ${PYTHON_VERSION}"

if ! python -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>&1; then
    log_error "PyTorch not available"
    exit 1
fi

if ! python -c "import x_transformers; print('x-transformers: OK')" 2>&1; then
    log_error "x-transformers not available"
    exit 1
fi

log_success "Dependencies verified"

# Step 4: Run comprehensive health checks
log_info "Running comprehensive health checks..."

cd "$PROJECT_ROOT"

if ! python deploy/health_check.py; then
    log_error "Health checks failed - system not ready for deployment"
    exit 1
fi

log_success "Health checks passed"

# Step 5: GPU verification
log_info "Verifying GPU availability..."

if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    GPU_MEMORY=$(python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}')")
    log_success "GPU detected: ${GPU_NAME} (${GPU_MEMORY} GB)"
else
    log_warning "No GPU detected - will run on CPU (slower)"
fi

# Step 6: Environment configuration
log_info "Configuring environment variables..."

# Check for JAVA_HOME (required for MineRL)
if [ -z "${JAVA_HOME:-}" ]; then
    log_warning "JAVA_HOME not set - MineRL may not work"
    log_info "Set with: export JAVA_HOME=/path/to/java8"
else
    log_success "JAVA_HOME: ${JAVA_HOME}"
fi

# Disable display for headless operation
export DISPLAY=""
log_info "Configured for headless operation"

# Step 7: Test model loading
log_info "Testing model loading (this may take a minute)..."

if python -c "
from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig
import sys
try:
    mineclip = load_mineclip_wconfig()
    print('MineCLIP loaded successfully')
except Exception as e:
    print(f'Failed to load MineCLIP: {e}')
    sys.exit(1)
"; then
    log_success "Models load successfully"
else
    log_error "Failed to load models"
    exit 1
fi

# Step 8: Deployment summary
echo ""
echo "==============================================="
echo "  Deployment Status: READY"
echo "==============================================="
log_success "System is ready for production deployment"
echo ""
echo "Available commands:"
echo "  1. Single agent:   ./deploy/launcher.py --prompt 'build a house'"
echo "  2. Batch mode:     ./deploy/launcher.py --batch prompts.txt"
echo "  3. Monitor system: ./deploy/monitor.py --watch"
echo "  4. Health check:   python deploy/health_check.py"
echo ""
echo "Logs saved to: ${DEPLOY_LOG}"
echo "==============================================="
echo ""
