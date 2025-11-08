#!/bin/bash

# Minecraft Server Startup Script for STEVE-1
# Starts a headless Minecraft server for AI agent testing

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$SERVER_DIR/logs"
CONFIG_DIR="$SERVER_DIR/config"
STEVE1_ROOT="/home/neo/STEVE-1"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}STEVE-1 Minecraft Server Startup${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Function to log messages
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_DIR/server.log"
}

# Function to check if xvfb is installed
check_xvfb() {
    if command -v xvfb-run &> /dev/null; then
        echo -e "${GREEN}✓${NC} xvfb is installed"
        log "xvfb found at $(which xvfb-run)"
        return 0
    else
        echo -e "${RED}✗${NC} xvfb is NOT installed"
        echo ""
        echo -e "${YELLOW}xvfb is required for headless Minecraft operation${NC}"
        echo ""
        echo "To install xvfb:"
        echo "  sudo apt-get update"
        echo "  sudo apt-get install -y xvfb x11-xserver-utils xdotool"
        echo ""
        log "ERROR: xvfb not found"
        return 1
    fi
}

# Function to check conda environment
check_conda() {
    if [[ "$CONDA_DEFAULT_ENV" == "steve1" ]]; then
        echo -e "${GREEN}✓${NC} steve1 conda environment active"
        log "Conda environment: steve1"
        return 0
    else
        echo -e "${YELLOW}!${NC} steve1 conda environment not active"
        echo "Activating steve1 environment..."
        source ~/miniconda3/etc/profile.d/conda.sh
        conda activate steve1
        if [[ "$CONDA_DEFAULT_ENV" == "steve1" ]]; then
            echo -e "${GREEN}✓${NC} steve1 environment activated"
            log "Activated steve1 environment"
            return 0
        else
            echo -e "${RED}✗${NC} Failed to activate steve1 environment"
            log "ERROR: Could not activate steve1 environment"
            return 1
        fi
    fi
}

# Function to check MineRL installation
check_minerl() {
    if python -c "import minerl" 2>/dev/null; then
        echo -e "${GREEN}✓${NC} MineRL is installed"
        log "MineRL verified"
        return 0
    else
        echo -e "${RED}✗${NC} MineRL is NOT installed"
        log "ERROR: MineRL not found"
        return 1
    fi
}

# Function to check Java
check_java() {
    if command -v java &> /dev/null; then
        JAVA_VERSION=$(java -version 2>&1 | head -n 1)
        echo -e "${GREEN}✓${NC} Java is installed: $JAVA_VERSION"
        log "Java version: $JAVA_VERSION"
        return 0
    else
        echo -e "${RED}✗${NC} Java is NOT installed"
        log "ERROR: Java not found"
        return 1
    fi
}

# Function to check if server is already running
check_running() {
    if pgrep -f "Xvfb.*:99" > /dev/null; then
        echo -e "${YELLOW}!${NC} Xvfb display server already running"
        log "WARNING: Xvfb already running"
        return 1
    fi
    echo -e "${GREEN}✓${NC} No conflicting processes found"
    return 0
}

# Function to start xvfb
start_xvfb() {
    log "Starting Xvfb display server on :99"
    Xvfb :99 -screen 0 1024x768x24 -ac +extension GLX +render -noreset &
    XVFB_PID=$!
    echo $XVFB_PID > "$LOG_DIR/xvfb.pid"
    export DISPLAY=:99

    # Wait for Xvfb to start
    sleep 2

    if ps -p $XVFB_PID > /dev/null; then
        echo -e "${GREEN}✓${NC} Xvfb started successfully (PID: $XVFB_PID)"
        log "Xvfb started with PID: $XVFB_PID"
        return 0
    else
        echo -e "${RED}✗${NC} Failed to start Xvfb"
        log "ERROR: Xvfb failed to start"
        return 1
    fi
}

# Main startup sequence
main() {
    START_TIME=$(date +%s)

    log "========================================="
    log "Starting Minecraft Server for STEVE-1"
    log "========================================="

    # Run checks
    echo "Running pre-flight checks..."
    echo ""

    if ! check_xvfb; then
        exit 1
    fi

    if ! check_conda; then
        exit 1
    fi

    if ! check_minerl; then
        exit 1
    fi

    if ! check_java; then
        exit 1
    fi

    if ! check_running; then
        echo ""
        echo -e "${YELLOW}Cleaning up existing processes...${NC}"
        pkill -f "Xvfb.*:99" 2>/dev/null || true
        sleep 1
    fi

    echo ""
    echo "Starting server components..."
    echo ""

    # Start Xvfb
    if ! start_xvfb; then
        exit 1
    fi

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}Server Started Successfully!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "Startup time: ${ELAPSED} seconds"
    echo "Display server: :99"
    echo "Xvfb PID: $(cat $LOG_DIR/xvfb.pid)"
    echo ""
    echo "Server is ready for STEVE-1 agent testing."
    echo ""
    echo "Next steps:"
    echo "  1. Check status: bash $SCRIPT_DIR/status.sh"
    echo "  2. Run test agent: cd $STEVE1_ROOT && xvfb-run python steve1/run_agent/run_agent.py --custom_text_prompt 'walk forward'"
    echo "  3. Stop server: bash $SCRIPT_DIR/stop_server.sh"
    echo ""

    log "Server started successfully in $ELAPSED seconds"
    log "========================================="
}

# Run main function
main "$@"
