# STEVE-1 Minecraft Server

Paper 1.18.2 server configured for multiplayer testing with STEVE-1 AI agent.

## Requirements

- Java 21+ (OpenJDK recommended)
- 2GB RAM minimum
- Port 25565 available

## Quick Start

### Start Server
```bash
cd minecraft-server
bash start-server.sh
```

### Connect Human Player
1. Open Minecraft Java Edition 1.18.2
2. Multiplayer → Direct Connect
3. Address: `localhost:25565`
4. Join world

### Connect STEVE-1 Bot
See main README.md for agent integration instructions.

## Server Configuration

- **Mode**: Creative (matches STEVE-1 capabilities)
- **Difficulty**: Peaceful (no mob interference)
- **Authentication**: Offline (local testing only)
- **Max Players**: 10 (1 AI + 9 humans)

## Troubleshooting

### Server Won't Start
- Verify Java version: `java -version`
- Check EULA accepted: `cat eula.txt`
- Verify port availability: `lsof -i :25565`

### Can't Connect
- Ensure server shows "Done!" message
- Check firewall not blocking port 25565
- Verify using correct Minecraft version (1.18.2)

## Next Steps

After server is running:
1. Deploy MineFlayer bot (Agent 2)
2. Connect Python action bridge (Agent 3)
3. Run integration test with STEVE-1
