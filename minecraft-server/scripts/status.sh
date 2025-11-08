#!/bin/bash

# Minecraft Server Status Check for STEVE-1
# Shows current server status and resource usage

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$SERVER_DIR/logs"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}STEVE-1 Minecraft Server Status${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Function to check if a process is running
is_running() {
    pgrep -f "$1" > /dev/null
}

# Function to get process count
process_count() {
    pgrep -f "$1" | wc -l
}

# Function to get uptime
get_uptime() {
    if [ -f "$LOG_DIR/xvfb.pid" ]; then
        XVFB_PID=$(cat "$LOG_DIR/xvfb.pid")
        if ps -p $XVFB_PID > /dev/null 2>&1; then
            ps -p $XVFB_PID -o etimes= | awk '{print $1}'
        else
            echo "0"
        fi
    else
        echo "0"
    fi
}

# Function to format uptime
format_uptime() {
    local seconds=$1
    local days=$((seconds / 86400))
    local hours=$(((seconds % 86400) / 3600))
    local minutes=$(((seconds % 3600) / 60))
    local secs=$((seconds % 60))

    if [ $days -gt 0 ]; then
        echo "${days}d ${hours}h ${minutes}m ${secs}s"
    elif [ $hours -gt 0 ]; then
        echo "${hours}h ${minutes}m ${secs}s"
    elif [ $minutes -gt 0 ]; then
        echo "${minutes}m ${secs}s"
    else
        echo "${secs}s"
    fi
}

# Check Xvfb status
echo -n "Xvfb Display Server: "
if is_running "Xvfb.*:99"; then
    echo -e "${GREEN}RUNNING${NC}"
    XVFB_COUNT=$(process_count "Xvfb.*:99")
    echo "  Processes: $XVFB_COUNT"
    if [ -f "$LOG_DIR/xvfb.pid" ]; then
        XVFB_PID=$(cat "$LOG_DIR/xvfb.pid")
        echo "  PID: $XVFB_PID"
    fi
    UPTIME_SECONDS=$(get_uptime)
    echo "  Uptime: $(format_uptime $UPTIME_SECONDS)"
else
    echo -e "${RED}NOT RUNNING${NC}"
fi

echo ""

# Check Java/Minecraft processes
echo -n "Minecraft Processes: "
MINECRAFT_COUNT=$(process_count "minecraft")
if [ $MINECRAFT_COUNT -gt 0 ]; then
    echo -e "${GREEN}$MINECRAFT_COUNT ACTIVE${NC}"
else
    echo -e "${YELLOW}NONE${NC}"
fi

echo ""

# Check conda environment
echo -n "Conda Environment: "
if [[ "$CONDA_DEFAULT_ENV" == "steve1" ]]; then
    echo -e "${GREEN}steve1${NC}"
else
    echo -e "${YELLOW}${CONDA_DEFAULT_ENV:-none}${NC} (should be 'steve1')"
fi

echo ""

# Check display variable
echo -n "DISPLAY Variable: "
if [ -n "$DISPLAY" ]; then
    echo -e "${GREEN}$DISPLAY${NC}"
else
    echo -e "${YELLOW}NOT SET${NC}"
fi

echo ""

# System resources
echo "System Resources:"
echo ""

# Memory usage
echo -n "  Memory Usage: "
if command -v free &> /dev/null; then
    MEM_USED=$(free -m | awk 'NR==2{printf "%.1f", $3/1024}')
    MEM_TOTAL=$(free -m | awk 'NR==2{printf "%.1f", $2/1024}')
    MEM_PERCENT=$(free | awk 'NR==2{printf "%.0f", $3*100/$2}')
    echo "${MEM_USED}GB / ${MEM_TOTAL}GB (${MEM_PERCENT}%)"
else
    echo "N/A"
fi

# CPU usage
echo -n "  CPU Usage: "
if command -v top &> /dev/null; then
    CPU_USAGE=$(top -bn1 | grep "Cpu(s)" | sed "s/.*, *\([0-9.]*\)%* id.*/\1/" | awk '{print 100 - $1"%"}')
    echo "$CPU_USAGE"
else
    echo "N/A"
fi

# GPU usage
echo -n "  GPU Usage: "
if command -v nvidia-smi &> /dev/null; then
    GPU_USAGE=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    GPU_MEM_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "$GPU_USAGE" ]; then
        echo "${GPU_USAGE}% (VRAM: ${GPU_MEM}MB / ${GPU_MEM_TOTAL}MB)"
    else
        echo "N/A"
    fi
else
    echo "N/A (nvidia-smi not available)"
fi

echo ""

# Log file status
echo "Log Files:"
if [ -d "$LOG_DIR" ]; then
    echo ""
    for log in server.log agent.log performance.log; do
        if [ -f "$LOG_DIR/$log" ]; then
            SIZE=$(du -h "$LOG_DIR/$log" | cut -f1)
            LINES=$(wc -l < "$LOG_DIR/$log")
            echo "  $log: $SIZE ($LINES lines)"
        else
            echo "  $log: Not created yet"
        fi
    done
else
    echo "  Log directory not found"
fi

echo ""

# Overall status
echo -e "${BLUE}========================================${NC}"
echo -n "Overall Status: "
if is_running "Xvfb.*:99"; then
    echo -e "${GREEN}SERVER READY${NC}"
    echo ""
    echo "The server is ready for STEVE-1 agent testing."
    echo ""
    echo "Run an agent with:"
    echo "  cd /home/neo/STEVE-1"
    echo "  xvfb-run python steve1/run_agent/run_agent.py \\"
    echo "    --custom_text_prompt 'walk forward' \\"
    echo "    --gameplay_length 500"
else
    echo -e "${YELLOW}SERVER NOT RUNNING${NC}"
    echo ""
    echo "Start the server with:"
    echo "  bash $SCRIPT_DIR/start_server.sh"
fi
echo -e "${BLUE}========================================${NC}"
echo ""
