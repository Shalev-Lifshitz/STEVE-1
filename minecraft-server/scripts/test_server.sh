#!/bin/bash

# Quick Server Test Script for STEVE-1
# Tests server functionality without requiring full agent run

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(dirname "$SCRIPT_DIR")"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}STEVE-1 Server Quick Test${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Test 1: Check if xvfb is available
echo -n "Test 1: xvfb availability... "
if command -v xvfb-run &> /dev/null; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${RED}FAIL${NC} (xvfb not installed - sudo apt-get install -y xvfb)"
    exit 1
fi

# Test 2: Check steve1 environment
echo -n "Test 2: steve1 environment... "
if [[ "$CONDA_DEFAULT_ENV" == "steve1" ]]; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${YELLOW}SKIP${NC} (run: conda activate steve1)"
    exit 1
fi

# Test 3: Check MineRL import
echo -n "Test 3: MineRL import... "
if python -c "import minerl" 2>/dev/null; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${RED}FAIL${NC} (MineRL not installed)"
    exit 1
fi

# Test 4: Start server
echo -n "Test 4: Server startup... "
bash "$SCRIPT_DIR/start_server.sh" > /dev/null 2>&1
if [ $? -eq 0 ]; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${RED}FAIL${NC}"
    exit 1
fi

# Wait a moment
sleep 2

# Test 5: Check server status
echo -n "Test 5: Server status... "
if pgrep -f "Xvfb.*:99" > /dev/null; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${RED}FAIL${NC}"
    bash "$SCRIPT_DIR/stop_server.sh" > /dev/null 2>&1
    exit 1
fi

# Test 6: Test MineRL environment creation
echo -n "Test 6: MineRL environment... "
TEST_OUTPUT=$(python -c "
import os
os.environ['DISPLAY'] = ':99'
try:
    import gym
    import minerl
    env = gym.make('MineRLNavigateDense-v0')
    env.close()
    print('SUCCESS')
except Exception as e:
    print(f'FAIL: {e}')
" 2>&1)

if [[ "$TEST_OUTPUT" == *"SUCCESS"* ]]; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${RED}FAIL${NC}"
    echo "  Error: $TEST_OUTPUT"
    bash "$SCRIPT_DIR/stop_server.sh" > /dev/null 2>&1
    exit 1
fi

# Test 7: Stop server
echo -n "Test 7: Server shutdown... "
bash "$SCRIPT_DIR/stop_server.sh" > /dev/null 2>&1
sleep 1
if ! pgrep -f "Xvfb.*:99" > /dev/null; then
    echo -e "${GREEN}PASS${NC}"
else
    echo -e "${YELLOW}WARNING${NC} (server may still be running)"
fi

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}All Tests Passed!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Server is ready for STEVE-1 agent testing."
echo ""
echo "Next steps:"
echo "  1. Start server: bash scripts/start_server.sh"
echo "  2. Run agent: cd /home/neo/STEVE-1 && xvfb-run python steve1/run_agent/run_agent.py --custom_text_prompt 'walk forward' --gameplay_length 500"
echo "  3. Stop server: bash scripts/stop_server.sh"
echo ""
