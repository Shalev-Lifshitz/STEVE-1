#!/bin/bash
# STEVE-1 MineCLIP Blocker Fix Script
# CTO Assessment - Critical Action Required
# Estimated Time: 4 hours
# Priority: IMMEDIATE

set -e  # Exit on error

echo "============================================"
echo "STEVE-1 MineCLIP Blocker Fix"
echo "CTO Assessment - Critical Priority"
echo "============================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo -e "${RED}ERROR: conda not found${NC}"
    echo "Please install miniconda3 or anaconda first"
    exit 1
fi

# Activate steve1 environment
echo -e "${YELLOW}Step 1: Activating steve1 conda environment${NC}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1
echo -e "${GREEN}✓ Environment activated${NC}"
echo ""

# Check current Python version
echo -e "${YELLOW}Step 2: Verifying Python environment${NC}"
python --version
which python
echo -e "${GREEN}✓ Python verified${NC}"
echo ""

# Check MineCLIP directory structure
echo -e "${YELLOW}Step 3: Checking MineCLIP installation${NC}"
if [ ! -d "/home/neo/MineCLIP" ]; then
    echo -e "${RED}ERROR: MineCLIP directory not found at /home/neo/MineCLIP${NC}"
    echo "Please clone MineCLIP repository first"
    exit 1
fi

echo "MineCLIP directory found"
echo "Checking structure..."
ls -la /home/neo/MineCLIP/mineclip/mineclip/
echo ""

# Check for utils module
echo -e "${YELLOW}Step 4: Checking for utils module${NC}"
if [ -f "/home/neo/MineCLIP/mineclip/mineclip/utils.py" ]; then
    echo -e "${GREEN}✓ utils.py found${NC}"
elif [ -d "/home/neo/MineCLIP/mineclip/mineclip/utils" ]; then
    echo -e "${GREEN}✓ utils directory found${NC}"
else
    echo -e "${RED}WARNING: utils module not found in expected location${NC}"
    echo "Searching for utils..."
    find /home/neo/MineCLIP -name "utils.py" -o -name "utils" -type d
fi
echo ""

# Test current MineCLIP import
echo -e "${YELLOW}Step 5: Testing current MineCLIP import${NC}"
echo "Attempting: import mineclip.utils"
if python -c "import mineclip.utils as U; print('SUCCESS: utils module imported')" 2>/dev/null; then
    echo -e "${GREEN}✓ MineCLIP utils already working!${NC}"
    echo "No fix needed - proceeding to verification..."
else
    echo -e "${RED}✗ MineCLIP utils import failed (expected)${NC}"
    echo "Proceeding with reinstallation..."
fi
echo ""

# Backup current installation
echo -e "${YELLOW}Step 6: Backing up current installation${NC}"
pip list | grep mineclip > /tmp/mineclip_before.txt || true
echo "Current mineclip version:"
cat /tmp/mineclip_before.txt
echo ""

# Uninstall MineCLIP
echo -e "${YELLOW}Step 7: Uninstalling current MineCLIP${NC}"
pip uninstall mineclip -y || echo "MineCLIP not installed via pip"
echo -e "${GREEN}✓ Uninstall complete${NC}"
echo ""

# Check if MineCLIP has setup.py
echo -e "${YELLOW}Step 8: Checking MineCLIP installation files${NC}"
cd /home/neo/MineCLIP
if [ -f "setup.py" ]; then
    echo "✓ setup.py found"
elif [ -f "pyproject.toml" ]; then
    echo "✓ pyproject.toml found"
else
    echo -e "${RED}ERROR: No setup.py or pyproject.toml found${NC}"
    echo "Cannot install MineCLIP"
    exit 1
fi

# Check for requirements
if [ -f "requirements.txt" ]; then
    echo "✓ requirements.txt found"
    echo "Installing requirements..."
    pip install -r requirements.txt
fi
echo ""

# Reinstall MineCLIP from source
echo -e "${YELLOW}Step 9: Reinstalling MineCLIP from source${NC}"
echo "Installing with: pip install -e ."
pip install -e .
echo -e "${GREEN}✓ Installation complete${NC}"
echo ""

# Check installation location
echo -e "${YELLOW}Step 10: Verifying installation${NC}"
pip list | grep mineclip
pip show mineclip || true
echo ""

# Test import again
echo -e "${YELLOW}Step 11: Testing MineCLIP imports${NC}"
echo ""

echo "Test 1: Import mineclip.utils"
if python -c "import mineclip.utils as U; print('✓ utils module imported successfully')"; then
    echo -e "${GREEN}✓ PASS: utils module works${NC}"
    UTILS_OK=1
else
    echo -e "${RED}✗ FAIL: utils module import failed${NC}"
    UTILS_OK=0
fi
echo ""

echo "Test 2: Import MineCLIP class"
if python -c "from mineclip import MineCLIP; print('✓ MineCLIP class imported successfully')"; then
    echo -e "${GREEN}✓ PASS: MineCLIP class works${NC}"
    MINECLIP_OK=1
else
    echo -e "${RED}✗ FAIL: MineCLIP class import failed${NC}"
    MINECLIP_OK=0
fi
echo ""

echo "Test 3: Import in STEVE-1 context"
cd /home/neo/STEVE-1
if python -c "from steve1.mineclip_code.load_mineclip import load; print('✓ STEVE-1 MineCLIP loader works')"; then
    echo -e "${GREEN}✓ PASS: STEVE-1 integration works${NC}"
    STEVE1_OK=1
else
    echo -e "${RED}✗ FAIL: STEVE-1 integration failed${NC}"
    STEVE1_OK=0
fi
echo ""

# Final status
echo "============================================"
echo "Fix Completion Status"
echo "============================================"

if [ $UTILS_OK -eq 1 ] && [ $MINECLIP_OK -eq 1 ] && [ $STEVE1_OK -eq 1 ]; then
    echo -e "${GREEN}"
    echo "✓✓✓ ALL TESTS PASSED ✓✓✓"
    echo ""
    echo "MineCLIP blocker is FIXED!"
    echo "System is now unblocked and ready for use."
    echo -e "${NC}"

    echo ""
    echo "Next Steps:"
    echo "1. Run full system test: python test_wrapper_simple.py"
    echo "2. Run test suite: pytest tests/ -v"
    echo "3. Proceed with Week 1 tasks (monitoring, tests)"
    echo ""
    echo "See: CTO_DEPENDENCY_RESOLUTION_PLAN.md for details"

    exit 0
else
    echo -e "${RED}"
    echo "✗✗✗ SOME TESTS FAILED ✗✗✗"
    echo ""
    echo "MineCLIP installation still has issues."
    echo -e "${NC}"

    echo ""
    echo "Troubleshooting steps:"
    echo "1. Check MineCLIP repository structure:"
    echo "   cd /home/neo/MineCLIP && git status"
    echo ""
    echo "2. Compare with official MineCLIP repo:"
    echo "   https://github.com/MineDojo/MineCLIP"
    echo ""
    echo "3. Check for missing files:"
    echo "   find /home/neo/MineCLIP -name '*.py' | grep utils"
    echo ""
    echo "4. Try manual installation:"
    echo "   cd /home/neo/MineCLIP"
    echo "   pip install -r requirements.txt"
    echo "   python setup.py develop"
    echo ""
    echo "5. If still failing, consider alternative approaches:"
    echo "   - Clone fresh MineCLIP repo"
    echo "   - Use OpenAI CLIP as fallback (see Technology Radar)"
    echo ""
    echo "See: CTO_DEPENDENCY_RESOLUTION_PLAN.md for detailed troubleshooting"

    exit 1
fi
