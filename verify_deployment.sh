#!/bin/bash
# Quick verification script for STEVE-1 production deployment

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}STEVE-1 Deployment Verification${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Check files exist
echo -e "${YELLOW}Checking deployment files...${NC}"

FILES=(
    "start_minecraft_builder.sh"
    "deploy/launcher.py"
    "deploy/monitor.py"
    "deploy/health_check.py"
    "deploy/test_suite.py"
    "deploy/benchmark.py"
    "deploy/multi_agent.sh"
    "deploy/config/production.yaml"
    "DEPLOYMENT_GUIDE.md"
    "OPERATIONS_RUNBOOK.md"
    "README_PRODUCTION.md"
    "PRODUCTION_READY.md"
)

MISSING=0
for file in "${FILES[@]}"; do
    if [[ -f "$file" ]]; then
        echo -e "  ${GREEN}✓${NC} $file"
    else
        echo -e "  ${RED}✗${NC} $file (MISSING)"
        MISSING=$((MISSING + 1))
    fi
done

echo ""

if [[ $MISSING -gt 0 ]]; then
    echo -e "${RED}✗ $MISSING file(s) missing${NC}"
    exit 1
fi

# Check executables
echo -e "${YELLOW}Checking executable permissions...${NC}"

EXEC_FILES=(
    "start_minecraft_builder.sh"
    "deploy/launcher.py"
    "deploy/monitor.py"
    "deploy/health_check.py"
    "deploy/test_suite.py"
    "deploy/benchmark.py"
    "deploy/multi_agent.sh"
)

for file in "${EXEC_FILES[@]}"; do
    if [[ -x "$file" ]]; then
        echo -e "  ${GREEN}✓${NC} $file"
    else
        echo -e "  ${YELLOW}⚠${NC} $file (not executable, fixing...)"
        chmod +x "$file"
    fi
done

echo ""

# Check directories
echo -e "${YELLOW}Checking directory structure...${NC}"

DIRS=(
    "deploy"
    "deploy/config"
    "data/weights"
    "data/weights/vpt"
    "data/weights/steve1"
    "data/weights/mineclip"
    "logs"
)

for dir in "${DIRS[@]}"; do
    if [[ -d "$dir" ]]; then
        echo -e "  ${GREEN}✓${NC} $dir/"
    else
        echo -e "  ${YELLOW}⚠${NC} $dir/ (creating...)"
        mkdir -p "$dir"
    fi
done

echo ""

# Check model weights
echo -e "${YELLOW}Checking model weights...${NC}"

WEIGHTS=(
    "data/weights/vpt/2x.model"
    "data/weights/vpt/rl-from-foundation-2x.weights"
    "data/weights/steve1/steve1.weights"
    "data/weights/steve1/steve1_prior.pt"
    "data/weights/mineclip/attn.pth"
)

WEIGHTS_OK=0
for weight in "${WEIGHTS[@]}"; do
    if [[ -f "$weight" ]]; then
        SIZE=$(du -h "$weight" | cut -f1)
        echo -e "  ${GREEN}✓${NC} $weight ($SIZE)"
        WEIGHTS_OK=$((WEIGHTS_OK + 1))
    else
        echo -e "  ${RED}✗${NC} $weight (MISSING)"
    fi
done

echo ""

# Summary
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Verification Summary${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

if [[ $MISSING -eq 0 ]] && [[ $WEIGHTS_OK -eq 5 ]]; then
    echo -e "${GREEN}✓ All checks passed!${NC}"
    echo ""
    echo -e "Deployment is ${GREEN}READY${NC} for production use."
    echo ""
    echo "Quick start:"
    echo "  ./start_minecraft_builder.sh --prompt \"build a house\""
    echo ""
    echo "Documentation:"
    echo "  README_PRODUCTION.md  - System overview"
    echo "  DEPLOYMENT_GUIDE.md   - Full guide"
    echo "  OPERATIONS_RUNBOOK.md - Operations"
    echo ""
    exit 0
else
    echo -e "${RED}✗ Verification failed${NC}"
    echo ""
    if [[ $MISSING -gt 0 ]]; then
        echo "  - $MISSING deployment file(s) missing"
    fi
    if [[ $WEIGHTS_OK -lt 5 ]]; then
        MISSING_WEIGHTS=$((5 - WEIGHTS_OK))
        echo "  - $MISSING_WEIGHTS model weight(s) missing"
        echo ""
        echo "Download weights with: ./download_weights.sh"
    fi
    echo ""
    exit 1
fi
