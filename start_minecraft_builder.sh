#!/bin/bash
# STEVE-1 Production Deployment - Quick Start
# Main entry point for launching Minecraft building agents

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
CONDA_ENV="steve1"
JAVA_HOME="/usr/lib/jvm/java-8-openjdk-amd64"
CONFIG_FILE="deploy/config/production.yaml"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}STEVE-1 Minecraft Builder${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Function to check if running in correct conda environment
check_environment() {
    if [[ -z "$CONDA_DEFAULT_ENV" ]] || [[ "$CONDA_DEFAULT_ENV" != "$CONDA_ENV" ]]; then
        echo -e "${YELLOW}Activating conda environment: $CONDA_ENV${NC}"
        source ~/miniconda3/bin/activate "$CONDA_ENV"
    else
        echo -e "${GREEN}✓ Conda environment: $CONDA_DEFAULT_ENV${NC}"
    fi
}

# Function to set environment variables
setup_environment() {
    echo -e "${YELLOW}Setting up environment...${NC}"

    # Java 8 for Minecraft
    export JAVA_HOME="$JAVA_HOME"
    export PATH="$JAVA_HOME/bin:$PATH"

    # Headless operation
    unset DISPLAY

    echo -e "${GREEN}✓ JAVA_HOME: $JAVA_HOME${NC}"
    echo -e "${GREEN}✓ Headless mode enabled${NC}"
}

# Function to run health checks
run_health_check() {
    echo ""
    echo -e "${YELLOW}Running health checks...${NC}"

    if python deploy/health_check.py; then
        echo -e "${GREEN}✓ Health checks passed${NC}"
        return 0
    else
        echo -e "${RED}✗ Health checks failed${NC}"
        echo -e "${YELLOW}Run './deploy/health_check.py' for details${NC}"
        return 1
    fi
}

# Parse command line arguments
PROMPT=""
BATCH_FILE=""
SKIP_HEALTH=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --prompt)
            PROMPT="$2"
            shift 2
            ;;
        --batch)
            BATCH_FILE="$2"
            shift 2
            ;;
        --skip-health)
            SKIP_HEALTH=true
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --prompt TEXT       Text prompt for single agent"
            echo "  --batch FILE        File with prompts (one per line)"
            echo "  --skip-health       Skip health checks"
            echo "  --help              Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 --prompt \"build a house\""
            echo "  $0 --batch prompts.txt"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate arguments
if [[ -z "$PROMPT" ]] && [[ -z "$BATCH_FILE" ]]; then
    echo -e "${RED}Error: Must specify --prompt or --batch${NC}"
    echo "Use --help for usage information"
    exit 1
fi

# Setup
check_environment
setup_environment

# Health check
if [[ "$SKIP_HEALTH" == false ]]; then
    if ! run_health_check; then
        echo ""
        echo -e "${RED}Health checks failed. Use --skip-health to bypass (not recommended).${NC}"
        exit 1
    fi
fi

# Launch agents
echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Launching Agent(s)${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

if [[ -n "$PROMPT" ]]; then
    echo -e "${GREEN}Prompt: \"$PROMPT\"${NC}"
    echo ""
    python deploy/launcher.py --prompt "$PROMPT" --config "$CONFIG_FILE"
elif [[ -n "$BATCH_FILE" ]]; then
    echo -e "${GREEN}Batch file: $BATCH_FILE${NC}"
    echo ""
    python deploy/launcher.py --batch "$BATCH_FILE" --config "$CONFIG_FILE"
fi

EXIT_CODE=$?

echo ""
echo -e "${BLUE}========================================${NC}"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo -e "${GREEN}✓ Deployment completed successfully${NC}"
else
    echo -e "${RED}✗ Deployment failed (exit code: $EXIT_CODE)${NC}"
fi
echo -e "${BLUE}========================================${NC}"

exit $EXIT_CODE
