#!/bin/bash
# STEVE-1 Multi-Agent Orchestration
# Launch multiple agents to work on coordinated tasks

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Configuration
MAX_AGENTS=4  # Safe for 12GB VRAM
LOGS_DIR="logs/multi_agent"
PIDS_FILE="logs/multi_agent_pids.txt"

mkdir -p "$LOGS_DIR"

# Function to cleanup on exit
cleanup() {
    echo ""
    echo -e "${YELLOW}Cleaning up agents...${NC}"

    if [[ -f "$PIDS_FILE" ]]; then
        while read -r pid; do
            if kill -0 "$pid" 2>/dev/null; then
                echo -e "${YELLOW}Stopping agent PID: $pid${NC}"
                kill "$pid" 2>/dev/null || true
            fi
        done < "$PIDS_FILE"
        rm "$PIDS_FILE"
    fi

    echo -e "${GREEN}✓ Cleanup complete${NC}"
}

trap cleanup EXIT INT TERM

# Parse arguments
NUM_AGENTS=2
TASK=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --agents)
            NUM_AGENTS="$2"
            shift 2
            ;;
        --task)
            TASK="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --agents N     Number of agents (default: 2, max: $MAX_AGENTS)"
            echo "  --task TEXT    Task description"
            echo "  --help         Show this help"
            echo ""
            echo "Examples:"
            echo "  $0 --agents 3 --task \"build a village\""
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Validate
if [[ -z "$TASK" ]]; then
    echo -e "${RED}Error: --task required${NC}"
    exit 1
fi

if [[ $NUM_AGENTS -gt $MAX_AGENTS ]]; then
    echo -e "${YELLOW}Warning: Limiting to $MAX_AGENTS agents (max for 12GB VRAM)${NC}"
    NUM_AGENTS=$MAX_AGENTS
fi

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}STEVE-1 Multi-Agent Deployment${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "${GREEN}Task: $TASK${NC}"
echo -e "${GREEN}Agents: $NUM_AGENTS${NC}"
echo ""

# Activate environment
source ~/miniconda3/bin/activate steve1

# Set environment
export JAVA_HOME="/usr/lib/jvm/java-8-openjdk-amd64"
export PATH="$JAVA_HOME/bin:$PATH"
unset DISPLAY

# Launch agents
rm -f "$PIDS_FILE"

for i in $(seq 1 "$NUM_AGENTS"); do
    AGENT_ID="agent_${i}"
    PROMPT="$TASK (agent $i of $NUM_AGENTS)"
    LOG_FILE="$LOGS_DIR/${AGENT_ID}.log"

    echo -e "${YELLOW}Launching $AGENT_ID...${NC}"

    python deploy/launcher.py \
        --prompt "$PROMPT" \
        --agent-id "$AGENT_ID" \
        > "$LOG_FILE" 2>&1 &

    PID=$!
    echo "$PID" >> "$PIDS_FILE"

    echo -e "${GREEN}✓ $AGENT_ID started (PID: $PID)${NC}"
    echo -e "  Log: $LOG_FILE"
    echo ""

    # Stagger launches to avoid resource contention
    if [[ $i -lt $NUM_AGENTS ]]; then
        sleep 5
    fi
done

# Monitor agents
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Monitoring Agents${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo "Press Ctrl+C to stop all agents"
echo ""

# Wait for all agents
while read -r pid; do
    wait "$pid" 2>/dev/null || true
done < "$PIDS_FILE"

echo ""
echo -e "${GREEN}✓ All agents completed${NC}"
