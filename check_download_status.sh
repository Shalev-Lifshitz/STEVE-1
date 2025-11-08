#!/bin/bash
# Check STEVE-1 weight download status

echo "======================================"
echo "STEVE-1 Download Status"
echo "======================================"
echo

# Check if weights directory exists
if [ ! -d "data/weights" ]; then
    echo "⏳ Weights directory not yet created"
    echo "   Download may still be starting..."
    exit 0
fi

# Check VPT weights
echo "VPT Model Weights:"
if [ -f "data/weights/vpt/2x.model" ]; then
    SIZE=$(du -h data/weights/vpt/2x.model | cut -f1)
    echo "  ✓ 2x.model - $SIZE"
else
    echo "  ⏳ 2x.model - downloading..."
fi

if [ -f "data/weights/vpt/rl-from-foundation-2x.weights" ]; then
    SIZE=$(du -h data/weights/vpt/rl-from-foundation-2x.weights | cut -f1)
    EXPECTED="948M"
    echo "  ✓ rl-from-foundation-2x.weights - $SIZE"
else
    # Check for partial download
    if [ -f "data/weights/vpt/rl-from-foundation-2x.weights.tmp" ]; then
        SIZE=$(du -h data/weights/vpt/rl-from-foundation-2x.weights.tmp | cut -f1 2>/dev/null || echo "0")
        echo "  ⏳ rl-from-foundation-2x.weights - $SIZE / 948M"
    else
        echo "  ⏳ rl-from-foundation-2x.weights - starting..."
    fi
fi

echo

# Check STEVE-1 weights
echo "STEVE-1 Weights:"
if [ -f "data/weights/steve1/steve1.weights" ]; then
    SIZE=$(du -h data/weights/steve1/steve1.weights | cut -f1)
    echo "  ✓ steve1.weights - $SIZE"
else
    echo "  ⏳ steve1.weights - waiting..."
fi

if [ -f "data/weights/steve1/steve1_prior.pt" ]; then
    SIZE=$(du -h data/weights/steve1/steve1_prior.pt | cut -f1)
    echo "  ✓ steve1_prior.pt - $SIZE"
else
    echo "  ⏳ steve1_prior.pt - waiting..."
fi

echo

# Check MineCLIP weights
echo "MineCLIP Weights:"
if [ -d "data/weights/mineclip" ] && [ "$(ls -A data/weights/mineclip 2>/dev/null)" ]; then
    echo "  ✓ MineCLIP weights present"
else
    echo "  ⏳ MineCLIP weights - waiting..."
fi

echo
echo "======================================"

# Overall status
VPT_DONE=false
STEVE1_DONE=false

[ -f "data/weights/vpt/2x.model" ] && [ -f "data/weights/vpt/rl-from-foundation-2x.weights" ] && VPT_DONE=true
[ -f "data/weights/steve1/steve1.weights" ] && [ -f "data/weights/steve1/steve1_prior.pt" ] && STEVE1_DONE=true

if $VPT_DONE && $STEVE1_DONE; then
    echo "Status: ✓ ALL WEIGHTS DOWNLOADED"
    echo
    echo "Ready to test! Run:"
    echo "  bash test_single_agent.sh"
elif $VPT_DONE; then
    echo "Status: ⏳ VPT complete, STEVE-1 downloading..."
else
    echo "Status: ⏳ Downloading... (6-10 min total)"
    echo
    echo "Check again with:"
    echo "  bash check_download_status.sh"
fi

echo "======================================"
