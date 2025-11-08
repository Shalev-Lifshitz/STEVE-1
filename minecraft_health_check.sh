#!/bin/bash

# STEVE-1 Minecraft Health Check Script
# Comprehensive diagnostic and troubleshooting tool
# Run with: bash minecraft_health_check.sh

set -e

PYTHON="/home/neo/miniconda3/envs/steve1/bin/python"
STEVE1_DIR="/home/neo/STEVE-1"
TEST_DIR="$STEVE1_DIR/tests"

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

# Output functions
print_header() {
    echo -e "\n${CYAN}╔════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}  $1"
    echo -e "${CYAN}╚════════════════════════════════════════════════════════════╝${NC}\n"
}

print_section() {
    echo -e "\n${BLUE}─ $1${NC}"
}

print_pass() {
    echo -e "${GREEN}✓${NC} $1"
}

print_fail() {
    echo -e "${RED}✗${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_info() {
    echo -e "${CYAN}ℹ${NC} $1"
}

# Main checks
main() {
    print_header "MINECRAFT SERVER HEALTH CHECK FOR STEVE-1"

    print_info "Timestamp: $(date)"
    print_info "Python: $PYTHON"
    print_info "STEVE-1 Dir: $STEVE1_DIR"

    # Check environment
    print_section "Environment Verification"

    if [ ! -d "/home/neo/miniconda3/envs/steve1" ]; then
        print_fail "steve1 conda environment not found"
        exit 1
    fi
    print_pass "steve1 conda environment exists"

    if [ ! -f "$PYTHON" ]; then
        print_fail "Python executable not found at $PYTHON"
        exit 1
    fi
    print_pass "Python executable found"

    # Python version
    PYTHON_VERSION=$($PYTHON --version 2>&1)
    print_info "Python: $PYTHON_VERSION"

    # Check disk space
    print_section "Disk Space"

    DISK_USAGE=$(df -h /home/neo | tail -1 | awk '{print $5}' | sed 's/%//')
    if [ "$DISK_USAGE" -lt 80 ]; then
        print_pass "Disk space available (${DISK_USAGE}% used)"
    else
        print_warn "Low disk space (${DISK_USAGE}% used)"
    fi

    # Check write permissions
    if touch "$STEVE1_DIR/.health_check_test" 2>/dev/null; then
        rm "$STEVE1_DIR/.health_check_test"
        print_pass "Write permissions OK"
    else
        print_fail "Cannot write to STEVE-1 directory"
        exit 1
    fi

    # Run diagnostics tests
    print_section "Running Diagnostic Tests"

    if [ -f "$TEST_DIR/minecraft_server_diagnostics.py" ]; then
        print_info "Running comprehensive diagnostics..."
        $PYTHON "$TEST_DIR/minecraft_server_diagnostics.py" || {
            print_warn "Some diagnostic checks failed"
        }
    else
        print_warn "Diagnostics script not found at $TEST_DIR/minecraft_server_diagnostics.py"
    fi

    # Run connection tests (light mode)
    print_section "Testing Connection Setup"

    if [ -f "$TEST_DIR/agent_environment_tester.py" ]; then
        print_info "Running connection tests (lightweight)..."
        $PYTHON "$TEST_DIR/agent_environment_tester.py" || {
            print_warn "Connection tests encountered issues"
        }
    else
        print_warn "Connection tester not found"
    fi

    # Summary
    print_section "Health Check Complete"

    print_info "For detailed information:"
    print_info "  Full diagnostics: $PYTHON $TEST_DIR/minecraft_server_diagnostics.py"
    print_info "  Connection tests: $PYTHON $TEST_DIR/agent_environment_tester.py --heavy"
    print_info "  Performance test: $PYTHON $TEST_DIR/performance_profiler.py --quick"

    print_pass "Health check completed successfully"
}

# Run main
main "$@"
