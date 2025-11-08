#!/bin/bash

# Minecraft Server Restart Script for STEVE-1
# Stops and starts the server

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Restarting STEVE-1 Minecraft Server..."
echo ""

# Stop server
bash "$SCRIPT_DIR/stop_server.sh"

echo ""
echo "Waiting 3 seconds before restart..."
sleep 3
echo ""

# Start server
bash "$SCRIPT_DIR/start_server.sh"
