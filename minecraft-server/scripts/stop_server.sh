#!/bin/bash

# Minecraft Server Shutdown Script for STEVE-1
# Gracefully stops the headless Minecraft server

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$SERVER_DIR/logs"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}STEVE-1 Minecraft Server Shutdown${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Function to log messages
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_DIR/server.log"
}

# Function to stop xvfb
stop_xvfb() {
    if [ -f "$LOG_DIR/xvfb.pid" ]; then
        XVFB_PID=$(cat "$LOG_DIR/xvfb.pid")
        if ps -p $XVFB_PID > /dev/null 2>&1; then
            echo "Stopping Xvfb (PID: $XVFB_PID)..."
            kill $XVFB_PID 2>/dev/null || true
            sleep 1

            # Force kill if still running
            if ps -p $XVFB_PID > /dev/null 2>&1; then
                echo "Force stopping Xvfb..."
                kill -9 $XVFB_PID 2>/dev/null || true
            fi

            echo -e "${GREEN}✓${NC} Xvfb stopped"
            log "Xvfb stopped (PID: $XVFB_PID)"
        else
            echo -e "${YELLOW}!${NC} Xvfb not running (PID $XVFB_PID not found)"
            log "WARNING: Xvfb PID not found"
        fi
        rm -f "$LOG_DIR/xvfb.pid"
    else
        echo -e "${YELLOW}!${NC} No Xvfb PID file found"
    fi
}

# Function to kill any remaining Xvfb processes
kill_xvfb_processes() {
    if pgrep -f "Xvfb.*:99" > /dev/null; then
        echo "Cleaning up remaining Xvfb processes..."
        pkill -f "Xvfb.*:99" 2>/dev/null || true
        sleep 1
        echo -e "${GREEN}✓${NC} Xvfb processes cleaned up"
        log "Cleaned up remaining Xvfb processes"
    fi
}

# Function to kill Java processes (Minecraft instances)
kill_minecraft_processes() {
    MINECRAFT_PIDS=$(pgrep -f "minecraft" || true)
    if [ -n "$MINECRAFT_PIDS" ]; then
        echo "Stopping Minecraft processes..."
        echo "$MINECRAFT_PIDS" | while read pid; do
            kill $pid 2>/dev/null || true
        done
        sleep 2

        # Force kill if still running
        MINECRAFT_PIDS=$(pgrep -f "minecraft" || true)
        if [ -n "$MINECRAFT_PIDS" ]; then
            echo "Force stopping Minecraft processes..."
            echo "$MINECRAFT_PIDS" | while read pid; do
                kill -9 $pid 2>/dev/null || true
            done
        fi

        echo -e "${GREEN}✓${NC} Minecraft processes stopped"
        log "Minecraft processes stopped"
    else
        echo -e "${YELLOW}!${NC} No Minecraft processes found"
    fi
}

# Function to clean up lock files
cleanup_locks() {
    echo "Cleaning up lock files..."

    # Remove MineRL lock files if they exist
    rm -f /tmp/minecraft-* 2>/dev/null || true
    rm -f /tmp/MineRL-* 2>/dev/null || true

    echo -e "${GREEN}✓${NC} Lock files cleaned up"
    log "Lock files cleaned up"
}

# Main shutdown sequence
main() {
    START_TIME=$(date +%s)

    log "========================================="
    log "Shutting down Minecraft Server"
    log "========================================="

    echo "Shutting down server components..."
    echo ""

    # Stop Xvfb
    stop_xvfb

    # Kill any remaining Xvfb processes
    kill_xvfb_processes

    # Kill Minecraft processes
    kill_minecraft_processes

    # Clean up lock files
    cleanup_locks

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}Server Stopped Successfully!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "Shutdown time: ${ELAPSED} seconds"
    echo ""

    log "Server stopped successfully in $ELAPSED seconds"
    log "========================================="
}

# Run main function
main "$@"
