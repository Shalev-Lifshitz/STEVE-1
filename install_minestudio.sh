#!/bin/bash
# MineStudio Installation Script for STEVE-1 Migration
# This script installs MineStudio and its dependencies in the steve1 conda environment

set -e  # Exit on error

echo "========================================="
echo "MineStudio Installation for STEVE-1"
echo "========================================="

# Check if steve1 environment exists
if ! conda env list | grep -q "^steve1 "; then
    echo "ERROR: steve1 conda environment not found!"
    echo "Please create the steve1 environment first."
    exit 1
fi

echo ""
echo "Step 1: Activating steve1 environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate steve1

echo ""
echo "Step 2: Checking Python version..."
PYTHON_VERSION=$(python --version)
echo "Found: $PYTHON_VERSION"

echo ""
echo "Step 3: Checking for Java/JDK 8..."
if command -v java &> /dev/null; then
    JAVA_VERSION=$(java -version 2>&1 | head -n 1)
    echo "Found: $JAVA_VERSION"
else
    echo "Installing OpenJDK 8..."
    conda install --channel=conda-forge openjdk=8 -y
fi

echo ""
echo "Step 4: Installing MineStudio from PyPI..."
pip install minestudio

echo ""
echo "Step 5: Installing rendering dependencies..."
echo "Installing Xvfb for CPU rendering..."
if command -v apt-get &> /dev/null; then
    echo "Note: Xvfb installation requires sudo. If this fails, install manually:"
    echo "  sudo apt-get install xvfb -y"
    sudo apt-get install xvfb -y 2>/dev/null || echo "Skipping Xvfb install (needs sudo)"
fi

echo ""
echo "Step 6: Verifying MineStudio installation..."
python -c "import minestudio; print(f'MineStudio version: {minestudio.__version__}')" || echo "Version check failed (may be normal)"

echo ""
echo "Step 7: Testing basic MineStudio import..."
python -c "from minestudio.simulator import MinecraftSim; print('MinecraftSim import successful!')"

echo ""
echo "========================================="
echo "Installation Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Test the installation: python test_minestudio_basic.py"
echo "2. Run the migration test: python test_minestudio_integration.py"
echo "3. Check the migration guide: MINESTUDIO_MIGRATION_GUIDE.md"
echo ""
echo "To verify MineStudio works, run:"
echo "  conda activate steve1"
echo "  python -m minestudio.simulator.entry"
echo ""
