#!/bin/bash
# STEVE-1 Minecraft Server Startup Script

echo "Starting STEVE-1 Minecraft Server..."
echo "Server will run on localhost:25565"
echo "Press Ctrl+C to stop the server"
echo ""

java -Xmx2G -Xms1G -jar paper-1.18.2-388.jar nogui
