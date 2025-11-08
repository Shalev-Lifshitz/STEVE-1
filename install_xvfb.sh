#!/bin/bash
# Install xvfb for MineStudio headless rendering

echo "Installing xvfb..."
sudo apt-get update
sudo apt-get install -y xvfb

echo ""
echo "Verifying installation..."
if which xvfb-run > /dev/null 2>&1; then
    echo "✅ xvfb-run installed successfully!"
    xvfb-run --version
else
    echo "❌ xvfb-run installation failed"
    exit 1
fi

echo ""
echo "🎉 MineStudio is ready to use!"
echo "The system will now use MineStudio (3x faster than MineDojo)"
