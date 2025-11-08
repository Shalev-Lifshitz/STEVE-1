#!/bin/bash
#
# STEVE-1 Quick Start Script
# Run a single agent with minimal configuration
#

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}STEVE-1 Quick Start${NC}"
echo ""

# Check if prompt provided
if [ $# -eq 0 ]; then
    echo "Usage: ./deploy/quick_start.sh \"your prompt here\""
    echo ""
    echo "Examples:"
    echo "  ./deploy/quick_start.sh \"build a house\""
    echo "  ./deploy/quick_start.sh \"mine diamonds\""
    echo "  ./deploy/quick_start.sh \"create a garden\""
    exit 1
fi

PROMPT="$1"

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate steve1

# Run health check
echo -e "${BLUE}Running health check...${NC}"
python deploy/health_check.py || {
    echo "Health check failed. Please run: ./deploy/production_deploy.sh"
    exit 1
}

# Launch agent
echo ""
echo -e "${GREEN}Launching agent with prompt: '${PROMPT}'${NC}"
echo ""

python deploy/launcher.py --prompt "${PROMPT}"

echo ""
echo -e "${GREEN}Agent execution complete!${NC}"
