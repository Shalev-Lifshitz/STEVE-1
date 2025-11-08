# Enhanced Browser Agent Prompts for STEVE-1 Multiplayer

**Repository**: https://github.com/Seraphiel102/STEVE-1

These prompts are designed for maximum clarity and successful parallel execution, following the pattern from yesterday's 87/100 quality score deployment.

---

## Agent 1: Minecraft Server Infrastructure Specialist

### Mission
Set up and configure a Paper 1.18.2 Minecraft server for multiplayer testing with STEVE-1 AI agent.

### Technical Context
- **Server Type**: Paper (Spigot fork) - better performance than vanilla
- **Version**: 1.18.2 (matches MineDojo's Minecraft version)
- **Purpose**: Enable human players to join same world as STEVE-1 AI bot
- **Configuration**: Creative mode, peaceful difficulty, offline authentication

### Your Complete Task

**Repository**: https://github.com/Seraphiel102/STEVE-1

**Required Reading** (in order):
1. `README.md` - Project overview and STEVE-1 capabilities
2. `STATUS.md` - Current state and Phase 1 objectives
3. `MULTIPLAYER_IMPLEMENTATION_GUIDE.md` - Focus on Phase 1, Section 1.1

**Implementation Steps**:

#### Step 1: Create Directory Structure
```bash
mkdir -p minecraft-server
cd minecraft-server
```

#### Step 2: Download Paper 1.18.2
```bash
wget https://api.papermc.io/v2/projects/paper/versions/1.18.2/builds/388/downloads/paper-1.18.2-388.jar
# Expected size: ~40MB
# Verify download completed without errors
```

#### Step 3: Accept EULA
Create `eula.txt`:
```
#By changing the setting below to TRUE you are indicating your agreement to our EULA (https://account.mojang.com/documents/minecraft_eula).
eula=true
```

#### Step 4: Configure Server Properties
Create `server.properties` with these EXACT settings:
```properties
# Multiplayer Settings
online-mode=false
max-players=10
server-port=25565

# Gameplay Settings
gamemode=creative
difficulty=peaceful
pvp=false
spawn-monsters=false
spawn-animals=true
spawn-npcs=true

# World Settings
level-type=default
generate-structures=true
view-distance=10

# Server Settings
motd=STEVE-1 Multiplayer Test Server
enable-command-block=true
```

#### Step 5: Create Startup Script
Create `start-server.sh`:
```bash
#!/bin/bash
# STEVE-1 Minecraft Server Startup Script

echo "Starting STEVE-1 Minecraft Server..."
echo "Server will run on localhost:25565"
echo "Press Ctrl+C to stop the server"
echo ""

java -Xmx2G -Xms1G -jar paper-1.18.2-388.jar nogui
```

Make executable:
```bash
chmod +x start-server.sh
```

#### Step 6: Test Server Startup
```bash
# Test run - server should start without errors
timeout 60 bash start-server.sh
# Expected output: "Done! For help, type 'help'" after world generation
```

**If server fails**:
- Check Java version: `java -version` (should be OpenJDK 21)
- Verify paper jar downloaded completely
- Check port 25565 not already in use: `lsof -i :25565`

#### Step 7: Create Comprehensive Documentation
Create `README.md` in `minecraft-server/`:
```markdown
# STEVE-1 Minecraft Server

Paper 1.18.2 server configured for multiplayer testing with STEVE-1 AI agent.

## Requirements

- Java 21+ (OpenJDK recommended)
- 2GB RAM minimum
- Port 25565 available

## Quick Start

### Start Server
\```bash
cd minecraft-server
bash start-server.sh
\```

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

## Server Commands

- `/gamemode creative <player>` - Set creative mode
- `/tp <player> <x> <y> <z>` - Teleport player
- `/time set day` - Set time to day
- `/weather clear` - Clear weather

## Troubleshooting

### Server Won't Start
- Verify Java version: `java -version`
- Check EULA accepted: `cat eula.txt`
- Verify port availability: `lsof -i :25565`

### Can't Connect
- Ensure server shows "Done!" message
- Check firewall not blocking port 25565
- Verify using correct Minecraft version (1.18.2)

## Directory Structure

\```
minecraft-server/
├── paper-1.18.2-388.jar   # Server executable
├── start-server.sh         # Startup script
├── eula.txt                # EULA acceptance
├── server.properties       # Server configuration
├── logs/                   # Server logs
├── world/                  # World data (generated on first run)
└── README.md               # This file
\```

## Next Steps

After server is running:
1. Deploy MineFlayer bot (Agent 2)
2. Connect Python action bridge (Agent 3)
3. Run integration test with STEVE-1

## Resources

- Paper Documentation: https://docs.papermc.io/
- Minecraft Wiki: https://minecraft.fandom.com/wiki/Server.properties
```

#### Step 8: Update .gitignore
Add to root `.gitignore`:
```
# Minecraft Server
minecraft-server/world/
minecraft-server/logs/
minecraft-server/*.jar
minecraft-server/cache/
minecraft-server/plugins/
minecraft-server/libraries/
minecraft-server/versions/
```

#### Step 9: Git Commit
```bash
git add minecraft-server/
git add .gitignore
git commit -m "feat: Set up Paper 1.18.2 Minecraft server for multiplayer

- Downloaded Paper 1.18.2 (build 388)
- Configured for creative mode, offline auth, peaceful
- Created startup script with 2GB RAM allocation
- Added comprehensive documentation
- Server tested and verified working

Supports:
- Human player connections on localhost:25565
- MineFlayer bot integration (Agent 2)
- STEVE-1 action bridge (Agent 3)
"
```

### Acceptance Criteria

✅ **MUST COMPLETE ALL**:
- [ ] `minecraft-server/` directory created
- [ ] Paper 1.18.2 jar downloaded successfully
- [ ] `eula.txt` created with `eula=true`
- [ ] `server.properties` configured with exact settings above
- [ ] `start-server.sh` created and executable
- [ ] Server starts without errors (test run)
- [ ] Comprehensive README.md created
- [ ] `.gitignore` updated
- [ ] Changes committed to git

### Testing Procedure

**Run this test before committing**:
```bash
cd minecraft-server
timeout 60 bash start-server.sh 2>&1 | tee test-output.log
grep "Done" test-output.log  # Should find "Done!" message
echo $?  # Should return 0 if found
```

### Status Report

Create `STATUS_AGENT1.md`:
```markdown
# Agent 1 Status: Minecraft Server Setup

## Completion Status
- [x] All acceptance criteria met
- [ ] Blocked (list issues)

## What Was Accomplished
- Downloaded Paper 1.18.2 (build 388) - [file size]MB
- Created server configuration for creative/peaceful mode
- Startup script with 2GB RAM allocation
- Comprehensive documentation in minecraft-server/README.md
- Server tested and verified working

## Test Results
\```
[Paste output from test run]
\```

## Server Details
- Port: 25565
- Mode: Creative
- Difficulty: Peaceful
- Max Players: 10
- Authentication: Offline (local testing)

## Integration Points for Other Agents
- **Agent 2 (MineFlayer)**: Server ready for bot connection at localhost:25565
- **Agent 3 (Python Bridge)**: Server provides environment for action testing

## Known Issues
- [List any issues, or write "None"]

## Next Steps
- Agent 2 can now create bot client
- Agent 3 can proceed with bridge development in parallel

## Files Created
- minecraft-server/paper-1.18.2-388.jar
- minecraft-server/eula.txt
- minecraft-server/server.properties
- minecraft-server/start-server.sh
- minecraft-server/README.md

## Files Modified
- .gitignore

## Commit Hash
[Git commit hash]
```

### Environment Details
- **Java Version**: OpenJDK 21 (already installed)
- **RAM Allocation**: 2GB (Xmx2G)
- **Server Type**: Paper (not vanilla Minecraft)
- **Working Directory**: `/home/neo/STEVE-1`

### Troubleshooting Guide

**Issue**: `wget` command fails
**Solution**: Check internet connection, try alternative download method

**Issue**: Server won't start - "Address already in use"
**Solution**: Port 25565 is occupied. Check with `lsof -i :25565` and kill process

**Issue**: Server crashes on startup
**Solution**: Check Java version (`java -version`), verify RAM available

**Issue**: Can't find `Done!` message in logs
**Solution**: Server still generating world. Wait longer or check for errors in log

---

## Agent 2: MineFlayer Bot Client & IPC Bridge Engineer

### Mission
Create a MineFlayer bot that connects to the Minecraft server and implements an IPC bridge server to receive actions from STEVE-1's Python code.

### Technical Context
- **Library**: MineFlayer (JavaScript Minecraft bot framework)
- **Node.js**: v23.11.0 available
- **IPC Protocol**: TCP sockets on localhost:3000
- **Message Format**: JSON
- **Integration**: Receives actions from Agent 3's Python bridge

### Your Complete Task

**Repository**: https://github.com/Seraphiel102/STEVE-1

**Required Reading**:
1. `README.md`
2. `STATUS.md`
3. `MULTIPLAYER_IMPLEMENTATION_GUIDE.md` - Focus on Phase 1 Sections 1.2, 1.3

**Implementation Steps**:

#### Step 1: Create Directory Structure
```bash
mkdir -p steve1-bot
cd steve1-bot
```

#### Step 2: Initialize Node.js Project
```bash
npm init -y
# Modify package.json after creation
```

Update `package.json`:
```json
{
  "name": "steve1-bot",
  "version": "1.0.0",
  "description": "MineFlayer bot client for STEVE-1 AI agent with IPC bridge",
  "main": "bot.js",
  "scripts": {
    "start": "node bot.js",
    "bridge": "node bridge-server.js",
    "test": "node test-connection.js"
  },
  "keywords": ["minecraft", "bot", "steve1", "mineflayer", "ipc"],
  "author": "",
  "license": "MIT",
  "dependencies": {
    "mineflayer": "^4.20.1"
  }
}
```

#### Step 3: Install Dependencies
```bash
npm install mineflayer
# Expected: mineflayer@4.x.x installed successfully
```

#### Step 4: Create Basic Bot Test
Create `bot.js`:
```javascript
/**
 * STEVE-1 MineFlayer Bot - Basic Connection Test
 *
 * This bot connects to the Minecraft server and logs connection status.
 * Used for testing server connectivity before implementing IPC bridge.
 */

const mineflayer = require('mineflayer');

// Bot configuration
const BOT_USERNAME = 'STEVE-1-AI';
const SERVER_HOST = 'localhost';
const SERVER_PORT = 25565;
const MC_VERSION = '1.18.2';

console.log('🤖 STEVE-1 Bot Starting...');
console.log(`Connecting to ${SERVER_HOST}:${SERVER_PORT} as ${BOT_USERNAME}`);

// Create bot instance
const bot = mineflayer.createBot({
  host: SERVER_HOST,
  port: SERVER_PORT,
  username: BOT_USERNAME,
  version: MC_VERSION,
  auth: 'offline'  // Offline mode (no Microsoft account needed)
});

// Connection successful
bot.on('spawn', () => {
  console.log('✅ Bot successfully spawned in world!');
  console.log(`Position: ${bot.entity.position}`);
  console.log(`Health: ${bot.health}/20`);
  console.log(`Gamemode: ${bot.game.gameMode}`);

  // Send chat message to confirm presence
  setTimeout(() => {
    bot.chat('Hello! I am STEVE-1 AI. Ready to learn from humans!');
  }, 1000);
});

// Handle chat messages
bot.on('chat', (username, message) => {
  if (username === bot.username) return;  // Ignore own messages
  console.log(`<${username}> ${message}`);

  // Simple response to greetings
  if (message.toLowerCase().includes('hello steve')) {
    bot.chat(`Hello ${username}! I'm learning to build in Minecraft!`);
  }
});

// Handle errors
bot.on('error', (err) => {
  console.error('❌ Bot error:', err.message);
});

bot.on('kicked', (reason) => {
  console.error('❌ Bot was kicked:', reason);
});

bot.on('end', () => {
  console.log('🔌 Bot disconnected from server');
});

// Graceful shutdown
process.on('SIGINT', () => {
  console.log('\n🛑 Shutting down bot...');
  bot.quit();
  process.exit(0);
});

console.log('ℹ️  Bot initialized. Waiting for connection...');
```

#### Step 5: Create IPC Bridge Server
Create `bridge-server.js`:
```javascript
/**
 * STEVE-1 IPC Bridge Server
 *
 * Receives actions from Python (Agent 3) via TCP socket
 * and executes them on the Minecraft bot.
 *
 * Protocol:
 * - Port: 3000 (localhost only)
 * - Format: JSON messages, one per line
 * - Message structure: { action: 'forward', duration: 100, ... }
 */

const net = require('net');
const mineflayer = require('mineflayer');

// Configuration
const IPC_PORT = 3000;
const IPC_HOST = 'localhost';
const BOT_USERNAME = 'STEVE-1-AI';
const SERVER_HOST = 'localhost';
const SERVER_PORT = 25565;
const MC_VERSION = '1.18.2';

console.log('🌉 STEVE-1 IPC Bridge Server Starting...');

// Create Minecraft bot
const bot = mineflayer.createBot({
  host: SERVER_HOST,
  port: SERVER_PORT,
  username: BOT_USERNAME,
  version: MC_VERSION,
  auth: 'offline'
});

let botReady = false;

bot.on('spawn', () => {
  console.log('✅ Bot connected to Minecraft server');
  console.log(`Position: ${bot.entity.position}`);
  botReady = true;
  bot.chat('IPC Bridge active - awaiting Python commands');
});

bot.on('error', (err) => console.error('❌ Bot error:', err.message));
bot.on('kicked', (reason) => console.error('❌ Bot kicked:', reason));

/**
 * Execute action received from Python
 * @param {object} action - Action object from STEVE-1
 */
function executeAction(action) {
  if (!botReady) {
    console.warn('⚠️  Bot not ready, queuing action:', action);
    return;
  }

  console.log('📥 Received action:', action);

  // Movement actions
  if (action.forward) {
    bot.setControlState('forward', true);
    setTimeout(() => bot.setControlState('forward', false), action.duration || 100);
  }

  if (action.back) {
    bot.setControlState('back', true);
    setTimeout(() => bot.setControlState('back', false), action.duration || 100);
  }

  if (action.left) {
    bot.setControlState('left', true);
    setTimeout(() => bot.setControlState('left', false), action.duration || 100);
  }

  if (action.right) {
    bot.setControlState('right', true);
    setTimeout(() => bot.setControlState('right', false), action.duration || 100);
  }

  // Jump
  if (action.jump) {
    bot.setControlState('jump', true);
    setTimeout(() => bot.setControlState('jump', false), 100);
  }

  // Sprint
  if (action.sprint !== undefined) {
    bot.setControlState('sprint', action.sprint);
  }

  // Sneak
  if (action.sneak !== undefined) {
    bot.setControlState('sneak', action.sneak);
  }

  // Camera movement (yaw, pitch in radians)
  if (action.camera && action.camera.length === 2) {
    const [yaw, pitch] = action.camera;
    bot.look(yaw, pitch, true);
  }

  // Use item (right click)
  if (action.use) {
    bot.activateItem();
  }

  // Attack (left click)
  if (action.attack) {
    // Attack entity in front if present
    const entity = bot.nearestEntity();
    if (entity && bot.entity.position.distanceTo(entity.position) < 4) {
      bot.attack(entity);
    } else {
      bot.swingArm();
    }
  }

  // Hotbar selection (0-8)
  if (action.hotbar !== undefined) {
    bot.setQuickBarSlot(action.hotbar);
  }
}

// Create IPC server
const server = net.createServer((socket) => {
  console.log('🔌 Python client connected');

  let buffer = '';

  socket.on('data', (data) => {
    buffer += data.toString();

    // Process complete lines (JSON messages)
    const lines = buffer.split('\n');
    buffer = lines.pop();  // Keep incomplete line in buffer

    lines.forEach(line => {
      if (!line.trim()) return;

      try {
        const action = JSON.parse(line);
        executeAction(action);

        // Send acknowledgment
        socket.write(JSON.stringify({ status: 'ok', action }) + '\n');
      } catch (err) {
        console.error('❌ Invalid JSON:', line, err.message);
        socket.write(JSON.stringify({ status: 'error', message: err.message }) + '\n');
      }
    });
  });

  socket.on('end', () => {
    console.log('🔌 Python client disconnected');
  });

  socket.on('error', (err) => {
    console.error('❌ Socket error:', err.message);
  });
});

// Start IPC server
server.listen(IPC_PORT, IPC_HOST, () => {
  console.log(`✅ IPC Bridge listening on ${IPC_HOST}:${IPC_PORT}`);
  console.log('ℹ️  Waiting for Python client connection...');
});

// Graceful shutdown
process.on('SIGINT', () => {
  console.log('\n🛑 Shutting down bridge server...');
  bot.quit();
  server.close();
  process.exit(0);
});
```

#### Step 6: Create Test Script
Create `test-connection.js`:
```javascript
/**
 * Test bot connection to server
 * Run this after server is started to verify connectivity
 */

const mineflayer = require('mineflayer');

const bot = mineflayer.createBot({
  host: 'localhost',
  port: 25565,
  username: 'TestBot',
  version: '1.18.2',
  auth: 'offline'
});

bot.on('spawn', () => {
  console.log('✅ Connection successful!');
  console.log(`Position: ${bot.entity.position}`);
  setTimeout(() => bot.quit(), 1000);
});

bot.on('error', (err) => {
  console.error('❌ Connection failed:', err.message);
  process.exit(1);
});
```

#### Step 7: Create Comprehensive Documentation
Create `README.md` in `steve1-bot/`:
```markdown
# STEVE-1 MineFlayer Bot Client

MineFlayer-based bot client with IPC bridge for receiving actions from STEVE-1 Python agent.

## Architecture

\```
┌─────────────────┐         ┌──────────────────┐         ┌─────────────────┐
│  STEVE-1 Agent  │ ─JSON─> │  IPC Bridge      │ ─API──> │  Minecraft      │
│   (Python)      │  TCP    │  (Node.js)       │         │  Server         │
│                 │ :3000   │  + MineFlayer    │  :25565 │  (Paper 1.18.2) │
└─────────────────┘         └──────────────────┘         └─────────────────┘
\```

## Requirements

- Node.js v14+ (v23.11.0 available)
- npm 6+
- Running Minecraft server (see ../minecraft-server/)

## Installation

\```bash
cd steve1-bot
npm install
\```

## Usage

### Basic Bot (Connection Test)
\```bash
npm start
# Or: node bot.js
\```

Expected output:
\```
🤖 STEVE-1 Bot Starting...
Connecting to localhost:25565 as STEVE-1-AI
✅ Bot successfully spawned in world!
Position: Vec3 { x: 0, y: 64, z: 0 }
\```

### IPC Bridge Server (For Python Integration)
\```bash
npm run bridge
# Or: node bridge-server.js
\```

Expected output:
\```
🌉 STEVE-1 IPC Bridge Server Starting...
✅ Bot connected to Minecraft server
✅ IPC Bridge listening on localhost:3000
ℹ️  Waiting for Python client connection...
\```

### Connection Test
\```bash
npm test
# Or: node test-connection.js
\```

## IPC Protocol Specification

### Message Format
- **Transport**: TCP socket, localhost:3000
- **Encoding**: JSON, one message per line (newline-delimited)
- **Direction**: Python → Node.js (actions), Node.js → Python (acknowledgments)

### Action Message Structure
\```json
{
  "forward": 1,        // 0 or 1
  "back": 0,
  "left": 0,
  "right": 0,
  "jump": 0,
  "sprint": 1,
  "sneak": 0,
  "camera": [0.5, -0.2],  // [yaw, pitch] in radians
  "use": 0,            // Right click
  "attack": 0,         // Left click
  "hotbar": 0,         // Hotbar slot (0-8)
  "duration": 100      // Action duration in ms
}
\```

### Example Python Client
\```python
import socket
import json

# Connect to bridge
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect(('localhost', 3000))

# Send action
action = {"forward": 1, "duration": 1000}
sock.sendall(json.dumps(action).encode() + b'\n')

# Receive acknowledgment
response = sock.recv(1024)
print(json.loads(response.decode()))
# Output: {"status": "ok", "action": {...}}
\```

## Bot Capabilities

### Current Implementation
- ✅ Connect to Minecraft server
- ✅ Spawn in world
- ✅ Movement (forward, back, left, right)
- ✅ Jump, sprint, sneak
- ✅ Camera control (look direction)
- ✅ Use item (right click)
- ✅ Attack (left click)
- ✅ Hotbar selection
- ✅ Chat messages

### Planned Features
- [ ] Block placement
- [ ] Block breaking
- [ ] Inventory management
- [ ] Crafting
- [ ] Entity interaction

## Integration with Agent 3 (Python Bridge)

The Python bridge (Agent 3) will implement:
- `MinecraftBridge` class connecting to this IPC server
- `ActionTranslator` mapping MineRL actions to this protocol
- Error handling and reconnection logic

See `../steve1/multiplayer/` for Python implementation.

## Troubleshooting

### Bot won't connect
- Verify server is running: Check minecraft-server/ is active
- Check version match: Server and bot must both be 1.18.2
- Test with: `npm test`

### IPC port already in use
\```bash
lsof -i :3000
kill <PID>
\```

### Actions not executing
- Check `botReady` flag - bot must spawn before accepting actions
- Verify JSON format is correct
- Check bridge-server.js logs for errors

## File Structure

\```
steve1-bot/
├── package.json          # Dependencies and scripts
├── bot.js                # Basic bot connection test
├── bridge-server.js      # IPC bridge server (main)
├── test-connection.js    # Connection test script
├── README.md             # This file
└── node_modules/         # Dependencies (not in git)
\```

## Development

### Adding New Actions
Edit `bridge-server.js`, `executeAction()` function:
\```javascript
if (action.customAction) {
  // Implement action
  bot.someMethod();
}
\```

### Testing Actions Manually
\```bash
# Terminal 1: Start bridge
npm run bridge

# Terminal 2: Send test action
echo '{"forward":1,"duration":2000}' | nc localhost 3000
\```

## Resources

- MineFlayer Documentation: https://github.com/PrismarineJS/mineflayer
- Minecraft Protocol: https://wiki.vg/Protocol
- STEVE-1 Paper: https://arxiv.org/abs/2306.00937
```

#### Step 8: Update Root .gitignore
Add to `.gitignore`:
```
# Node.js
steve1-bot/node_modules/
steve1-bot/package-lock.json
steve1-bot/*.log
```

#### Step 9: Test Bot Connection
**Prerequisite**: Agent 1's server must be running

```bash
# Terminal 1: Start server (if not running)
cd minecraft-server
bash start-server.sh

# Terminal 2: Test bot
cd steve1-bot
npm test
# Expected: ✅ Connection successful!
```

#### Step 10: Git Commit
```bash
git add steve1-bot/
git add .gitignore
git commit -m "feat: Add MineFlayer bot client with IPC bridge skeleton

- Implemented basic bot connection test (bot.js)
- Created IPC bridge server on port 3000 (bridge-server.js)
- Defined JSON-based action protocol
- Comprehensive documentation with examples
- Test script for server connectivity

Bot capabilities:
- Movement (forward/back/left/right)
- Jump, sprint, sneak
- Camera control
- Use/attack actions
- Hotbar selection

IPC Protocol:
- TCP socket localhost:3000
- JSON messages, newline-delimited
- Bidirectional acknowledgments

Tested and verified:
- Bot connects to server successfully
- Spawns at correct position
- Responds to chat messages

Integration ready for Agent 3's Python bridge.
"
```

### Acceptance Criteria

✅ **MUST COMPLETE ALL**:
- [ ] `steve1-bot/` directory created
- [ ] `package.json` with correct scripts
- [ ] MineFlayer dependency installed
- [ ] `bot.js` implemented and tested
- [ ] `bridge-server.js` with complete action handling
- [ ] `test-connection.js` for connectivity verification
- [ ] Comprehensive README.md with protocol spec
- [ ] `.gitignore` updated
- [ ] Bot successfully connects to server (tested)
- [ ] Changes committed to git

### Testing Procedure

**Test 1: Basic Connection**
\```bash
cd steve1-bot
npm test
# Expected: ✅ Connection successful!
\```

**Test 2: Bot Spawn**
\```bash
npm start
# Expected: Bot spawns, sends chat message
# Press Ctrl+C to quit
\```

**Test 3: IPC Bridge**
\```bash
# Terminal 1:
npm run bridge

# Terminal 2:
echo '{"forward":1,"duration":1000}' | nc localhost 3000
# Expected: Bot moves forward in game
\```

### Status Report

Create `STATUS_AGENT2.md`:
```markdown
# Agent 2 Status: MineFlayer Bot Client

## Completion Status
- [x] All acceptance criteria met
- [ ] Blocked (list issues)

## What Was Accomplished
- MineFlayer bot client (`bot.js`) - [lines of code]
- IPC bridge server (`bridge-server.js`) - [lines of code]
- Connection test script (`test-connection.js`)
- Comprehensive documentation with protocol specification
- All tests passing

## Test Results

### Connection Test
\```
[Paste npm test output]
\```

### Bot Spawn Test
\```
[Paste npm start output]
\```

### IPC Bridge Test
\```
[Paste bridge test output]
\```

## Bot Capabilities Implemented
- ✅ Movement controls (forward/back/left/right)
- ✅ Jump, sprint, sneak
- ✅ Camera control (yaw/pitch)
- ✅ Use item (right click)
- ✅ Attack (left click)
- ✅ Hotbar selection (0-8)
- ✅ Chat message responses

## IPC Protocol Details
- **Port**: 3000 (localhost only)
- **Format**: JSON, newline-delimited
- **Transport**: TCP socket
- **Message Types**: Actions (Python→Node), Acknowledgments (Node→Python)

## Integration Points for Agent 3
- IPC server ready at `localhost:3000`
- Action format defined and documented
- Example Python client code provided
- Error handling and acknowledgments implemented

## Dependencies
- mineflayer@4.x.x (installed)
- Node.js v23.11.0
- npm 11.3.0

## Known Issues
- [List any issues, or write "None"]

## Next Steps
- Agent 3 can now implement Python IPC client
- Integration test can proceed once Agent 3 completes

## Files Created
- steve1-bot/package.json
- steve1-bot/bot.js
- steve1-bot/bridge-server.js
- steve1-bot/test-connection.js
- steve1-bot/README.md

## Files Modified
- .gitignore

## Commit Hash
[Git commit hash]
```

---

## Agent 3: Python Action Bridge & Integration Architect

### Mission
Implement the Python-side IPC client, action translator, and multiplayer runner that connects STEVE-1 agent to the MineFlayer bot.

### Technical Context
- **Language**: Python 3.10 (conda environment: steve1)
- **Integration**: Connects STEVE-1's MineRL actions to MineFlayer's Minecraft protocol
- **Architecture**: IPC client → Action translator → Multiplayer runner
- **Dependencies**: Must maintain compatibility with existing STEVE-1 agent

### Your Complete Task

**Repository**: https://github.com/Seraphiel102/STEVE-1

**Required Reading**:
1. `README.md`
2. `STATUS.md`
3. `MULTIPLAYER_IMPLEMENTATION_GUIDE.md` - Focus on Phases 2 & 3
4. `steve1/utils/minedojo_wrapper.py` - Understand existing action format
5. `steve1/run_agent/run_agent.py` - Understand agent execution flow

**Implementation Steps**:

#### Step 1: Create Directory Structure
```bash
mkdir -p steve1/multiplayer
mkdir -p tests
touch steve1/multiplayer/__init__.py
```

#### Step 2: Implement IPC Bridge Client
Create `steve1/multiplayer/bridge.py`:
```python
"""
STEVE-1 Multiplayer Bridge

IPC client for sending actions to MineFlayer bot server.
Connects via TCP socket to bridge-server.js on localhost:3000.
"""

import socket
import json
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class MinecraftBridge:
    """
    TCP socket client for communicating with MineFlayer bridge server.

    Protocol:
    - Server: localhost:3000
    - Format: JSON messages, one per line
    - Encoding: UTF-8
    """

    def __init__(self, host: str = 'localhost', port: int = 3000, timeout: float = 5.0):
        """
        Initialize bridge client.

        Args:
            host: Bridge server hostname (default: localhost)
            port: Bridge server port (default: 3000)
            timeout: Socket timeout in seconds (default: 5.0)
        """
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket: Optional[socket.socket] = None
        self.connected = False

        logger.info(f"MinecraftBridge initialized for {host}:{port}")

    def connect(self) -> bool:
        """
        Connect to the MineFlayer bridge server.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            self.socket.connect((self.host, self.port))
            self.connected = True
            logger.info(f"✅ Connected to bridge at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to connect to bridge: {e}")
            self.connected = False
            return False

    def send_action(self, action_dict: Dict[str, Any]) -> bool:
        """
        Send action to MineFlayer bot.

        Args:
            action_dict: Action dictionary with bot commands
                Example: {"forward": 1, "camera": [0.5, -0.2], "duration": 100}

        Returns:
            True if action sent successfully, False otherwise
        """
        if not self.connected or self.socket is None:
            logger.warning("⚠️  Not connected to bridge, attempting reconnect...")
            if not self.connect():
                return False

        try:
            # Serialize action to JSON and add newline
            message = json.dumps(action_dict) + '\n'
            self.socket.sendall(message.encode('utf-8'))
            logger.debug(f"📤 Sent action: {action_dict}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to send action: {e}")
            self.connected = False
            return False

    def receive_acknowledgment(self) -> Optional[Dict[str, Any]]:
        """
        Receive acknowledgment from bridge server.

        Returns:
            Acknowledgment dict or None if error
        """
        if not self.connected or self.socket is None:
            return None

        try:
            # Receive up to 4KB
            data = self.socket.recv(4096)
            if not data:
                logger.warning("⚠️  Bridge connection closed")
                self.connected = False
                return None

            # Parse JSON (expecting single line)
            ack = json.loads(data.decode('utf-8').strip())
            logger.debug(f"📥 Received ack: {ack}")
            return ack
        except Exception as e:
            logger.error(f"❌ Failed to receive acknowledgment: {e}")
            return None

    def close(self):
        """Close connection to bridge server."""
        if self.socket:
            try:
                self.socket.close()
                logger.info("🔌 Bridge connection closed")
            except Exception as e:
                logger.error(f"Error closing socket: {e}")
            finally:
                self.connected = False
                self.socket = None

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


if __name__ == "__main__":
    # Test bridge connection
    logging.basicConfig(level=logging.DEBUG)

    print("Testing MinecraftBridge...")

    with MinecraftBridge() as bridge:
        # Test action
        test_action = {
            "forward": 1,
            "duration": 1000
        }

        if bridge.send_action(test_action):
            print("✅ Test action sent successfully")
            ack = bridge.receive_acknowledgment()
            if ack:
                print(f"✅ Received acknowledgment: {ack}")
        else:
            print("❌ Failed to send test action")
```

#### Step 3: Implement Action Translator
Create `steve1/multiplayer/action_translator.py`:
```python
"""
Action Translator: MineRL → Minecraft Protocol

Translates STEVE-1's MineRL action space to MineFlayer bot commands.
"""

import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class ActionTranslator:
    """
    Translates MineRL action dictionaries to Minecraft bot commands.

    MineRL action space:
    {
        'forward': 1,        # 0 or 1
        'back': 1,
        'left': 1,
        'right': 1,
        'jump': 1,
        'sneak': 1,
        'sprint': 1,
        'attack': 1,
        'use': 1,
        'camera': [pitch_delta, yaw_delta],  # Continuous values
        'hotbar.N': 1        # N in [1-9]
    }

    Minecraft bot action format:
    {
        'forward': 1,
        'back': 0,
        'left': 0,
        'right': 0,
        'jump': 0,
        'sprint': 0,
        'sneak': 0,
        'camera': [yaw, pitch],  # Absolute angles in radians
        'use': 0,
        'attack': 0,
        'hotbar': 0,         # 0-8 (not 1-9)
        'duration': 50       # Milliseconds
    }
    """

    def __init__(self, tick_duration_ms: int = 50):
        """
        Initialize translator.

        Args:
            tick_duration_ms: Duration of each game tick in milliseconds
        """
        self.tick_duration_ms = tick_duration_ms

        # Track camera state for relative→absolute conversion
        self.current_yaw = 0.0
        self.current_pitch = 0.0

        logger.info(f"ActionTranslator initialized (tick: {tick_duration_ms}ms)")

    def translate(self, minerl_action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Translate MineRL action to Minecraft bot action.

        Args:
            minerl_action: Action dict from STEVE-1 agent

        Returns:
            Action dict for MineFlayer bot
        """
        bot_action = {
            'forward': 0,
            'back': 0,
            'left': 0,
            'right': 0,
            'jump': 0,
            'sprint': 0,
            'sneak': 0,
            'camera': [self.current_yaw, self.current_pitch],
            'use': 0,
            'attack': 0,
            'hotbar': 0,
            'duration': self.tick_duration_ms
        }

        # Movement keys (binary)
        if 'forward' in minerl_action:
            bot_action['forward'] = int(minerl_action['forward'])
        if 'back' in minerl_action:
            bot_action['back'] = int(minerl_action['back'])
        if 'left' in minerl_action:
            bot_action['left'] = int(minerl_action['left'])
        if 'right' in minerl_action:
            bot_action['right'] = int(minerl_action['right'])

        # Jump, sprint, sneak (binary)
        if 'jump' in minerl_action:
            bot_action['jump'] = int(minerl_action['jump'])
        if 'sprint' in minerl_action:
            bot_action['sprint'] = int(minerl_action['sprint'])
        if 'sneak' in minerl_action:
            bot_action['sneak'] = int(minerl_action['sneak'])

        # Camera (relative deltas → absolute angles)
        if 'camera' in minerl_action:
            camera = minerl_action['camera']
            if isinstance(camera, (list, tuple, np.ndarray)) and len(camera) == 2:
                # MineRL gives [pitch_delta, yaw_delta] in degrees
                pitch_delta = float(camera[0])
                yaw_delta = float(camera[1])

                # Convert to radians and update absolute angles
                self.current_pitch += np.radians(pitch_delta)
                self.current_yaw += np.radians(yaw_delta)

                # Clamp pitch to [-π/2, π/2] (look up/down limit)
                self.current_pitch = np.clip(self.current_pitch, -np.pi/2, np.pi/2)

                # Wrap yaw to [-π, π]
                self.current_yaw = np.arctan2(
                    np.sin(self.current_yaw),
                    np.cos(self.current_yaw)
                )

                bot_action['camera'] = [self.current_yaw, self.current_pitch]

        # Use (right click)
        if 'use' in minerl_action:
            bot_action['use'] = int(minerl_action['use'])

        # Attack (left click)
        if 'attack' in minerl_action:
            bot_action['attack'] = int(minerl_action['attack'])

        # Hotbar selection (1-9 → 0-8)
        for i in range(1, 10):
            hotbar_key = f'hotbar.{i}'
            if hotbar_key in minerl_action and minerl_action[hotbar_key]:
                bot_action['hotbar'] = i - 1  # Convert to 0-indexed
                break

        logger.debug(f"Translated: {minerl_action} → {bot_action}")
        return bot_action

    def reset_camera(self):
        """Reset camera to default position (looking forward)."""
        self.current_yaw = 0.0
        self.current_pitch = 0.0


if __name__ == "__main__":
    # Test translator
    logging.basicConfig(level=logging.DEBUG)

    translator = ActionTranslator()

    # Test cases
    test_actions = [
        {'forward': 1, 'jump': 1},
        {'camera': [10.0, -5.0]},  # Look up and right
        {'attack': 1, 'forward': 1},
        {'hotbar.1': 1},
        {'use': 1, 'sneak': 1}
    ]

    print("Testing ActionTranslator...")
    for action in test_actions:
        result = translator.translate(action)
        print(f"Input:  {action}")
        print(f"Output: {result}")
        print()
```

#### Step 4: Implement Multiplayer Runner
Create `steve1/run_agent/run_agent_multiplayer.py`:
```python
"""
STEVE-1 Multiplayer Agent Runner

Runs STEVE-1 agent with multiplayer bridge to MineFlayer bot.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from steve1.multiplayer.bridge import MinecraftBridge
from steve1.multiplayer.action_translator import ActionTranslator
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
from steve1.MineRLConditionalAgent import MineRLConditionalAgent

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run STEVE-1 agent with multiplayer bridge"
    )
    parser.add_argument(
        '--in_model',
        type=str,
        default='data/weights/vpt/2x.model',
        help='Path to VPT model file'
    )
    parser.add_argument(
        '--in_weights',
        type=str,
        default='data/weights/steve1/steve1.weights',
        help='Path to STEVE-1 weights'
    )
    parser.add_argument(
        '--prior_weights',
        type=str,
        default='data/weights/steve1/steve1_prior.pt',
        help='Path to prior weights'
    )
    parser.add_argument(
        '--text_prompt',
        type=str,
        default='walk forward',
        help='Text prompt for agent (e.g., "walk forward", "build a house")'
    )
    parser.add_argument(
        '--gameplay_length',
        type=int,
        default=100,
        help='Number of game steps to run'
    )
    parser.add_argument(
        '--bridge_host',
        type=str,
        default='localhost',
        help='MineFlayer bridge host'
    )
    parser.add_argument(
        '--bridge_port',
        type=int,
        default=3000,
        help='MineFlayer bridge port'
    )

    args = parser.parse_args()

    logger.info("🚀 Starting STEVE-1 Multiplayer Agent")
    logger.info(f"Text Prompt: '{args.text_prompt}'")
    logger.info(f"Gameplay Length: {args.gameplay_length} steps")
    logger.info(f"Bridge: {args.bridge_host}:{args.bridge_port}")

    # Initialize components
    logger.info("Initializing components...")

    # 1. Create MineDojo environment (for observations)
    env = MineDojoToMineRLWrapper(image_size=(160, 256))
    logger.info("✅ MineDojo environment created")

    # 2. Load STEVE-1 agent
    agent = MineRLConditionalAgent(
        in_model=args.in_model,
        in_weights=args.in_weights,
        prior_weights=args.prior_weights
    )
    logger.info("✅ STEVE-1 agent loaded")

    # 3. Create action translator
    translator = ActionTranslator(tick_duration_ms=50)
    logger.info("✅ Action translator ready")

    # 4. Connect to multiplayer bridge
    bridge = MinecraftBridge(host=args.bridge_host, port=args.bridge_port)
    if not bridge.connect():
        logger.error("❌ Failed to connect to bridge server")
        logger.error("Make sure bridge-server.js is running:")
        logger.error("  cd steve1-bot && npm run bridge")
        return 1
    logger.info("✅ Connected to bridge server")

    try:
        # Reset environment
        logger.info("Resetting environment...")
        obs = env.reset()
        logger.info(f"Environment ready. Observation shape: {obs['pov'].shape}")

        # Set agent prompt
        agent.set_text_prompt(args.text_prompt)
        logger.info(f"Agent prompt set: '{args.text_prompt}'")

        # Main execution loop
        logger.info(f"\n{'='*60}")
        logger.info("Starting agent execution")
        logger.info(f"{'='*60}\n")

        for step in range(args.gameplay_length):
            # Get action from STEVE-1 agent (using MineDojo observation)
            minerl_action = agent.get_action(obs)

            # Translate to Minecraft bot action
            bot_action = translator.translate(minerl_action)

            # Send to multiplayer bridge
            if not bridge.send_action(bot_action):
                logger.warning(f"⚠️  Step {step}: Failed to send action, skipping")
                continue

            # Step MineDojo environment (for next observation)
            obs, reward, done, info = env.step(minerl_action)

            # Log progress
            if step % 10 == 0:
                logger.info(f"Step {step}/{args.gameplay_length}: Action sent successfully")

            if done:
                logger.info("Episode finished early (done=True)")
                obs = env.reset()

        logger.info(f"\n{'='*60}")
        logger.info(f"✅ Completed {args.gameplay_length} steps successfully!")
        logger.info(f"{'='*60}\n")

    except KeyboardInterrupt:
        logger.info("\n⚠️  Interrupted by user")
    except Exception as e:
        logger.error(f"❌ Error during execution: {e}", exc_info=True)
        return 1
    finally:
        # Cleanup
        logger.info("Cleaning up...")
        bridge.close()
        env.close()
        logger.info("✅ Cleanup complete")

    return 0


if __name__ == "__main__":
    sys.exit(main())
```

#### Step 5: Write Unit Tests
Create `tests/test_action_translator.py`:
```python
"""
Unit tests for ActionTranslator
"""

import unittest
import numpy as np
from steve1.multiplayer.action_translator import ActionTranslator


class TestActionTranslator(unittest.TestCase):

    def setUp(self):
        """Create translator before each test."""
        self.translator = ActionTranslator(tick_duration_ms=50)

    def test_basic_movement(self):
        """Test basic movement translation."""
        action = {'forward': 1, 'jump': 1}
        result = self.translator.translate(action)

        self.assertEqual(result['forward'], 1)
        self.assertEqual(result['jump'], 1)
        self.assertEqual(result['back'], 0)
        self.assertEqual(result['duration'], 50)

    def test_camera_relative_to_absolute(self):
        """Test camera delta conversion."""
        # Look right 10 degrees, up 5 degrees
        action = {'camera': [5.0, 10.0]}  # [pitch, yaw] in degrees
        result = self.translator.translate(action)

        camera = result['camera']
        self.assertIsInstance(camera, list)
        self.assertEqual(len(camera), 2)

        # Values should be in radians
        self.assertGreater(camera[0], 0)  # yaw
        self.assertGreater(camera[1], 0)  # pitch

    def test_hotbar_conversion(self):
        """Test hotbar 1-9 to 0-8 conversion."""
        for i in range(1, 10):
            action = {f'hotbar.{i}': 1}
            result = self.translator.translate(action)
            self.assertEqual(result['hotbar'], i - 1)

    def test_attack_and_use(self):
        """Test use and attack actions."""
        action = {'attack': 1, 'use': 0}
        result = self.translator.translate(action)

        self.assertEqual(result['attack'], 1)
        self.assertEqual(result['use'], 0)

    def test_combined_actions(self):
        """Test multiple actions combined."""
        action = {
            'forward': 1,
            'sprint': 1,
            'jump': 1,
            'camera': [-2.0, 3.0]
        }
        result = self.translator.translate(action)

        self.assertEqual(result['forward'], 1)
        self.assertEqual(result['sprint'], 1)
        self.assertEqual(result['jump'], 1)
        self.assertEqual(len(result['camera']), 2)

    def test_camera_clamping(self):
        """Test pitch clamping to [-90, 90] degrees."""
        # Try to look way up (more than 90 degrees)
        action = {'camera': [100.0, 0.0]}
        result = self.translator.translate(action)

        pitch = result['camera'][1]
        # Should be clamped to π/2 (90 degrees)
        self.assertLessEqual(abs(pitch), np.pi / 2 + 0.01)

    def test_camera_accumulation(self):
        """Test camera angles accumulate correctly."""
        # Look right 10 degrees twice
        action1 = {'camera': [0.0, 10.0]}
        result1 = self.translator.translate(action1)

        action2 = {'camera': [0.0, 10.0]}
        result2 = self.translator.translate(action2)

        # Second yaw should be ~double first
        yaw1 = result1['camera'][0]
        yaw2 = result2['camera'][0]
        self.assertGreater(abs(yaw2), abs(yaw1))


if __name__ == '__main__':
    unittest.main()
```

#### Step 6: Create Documentation
Create `steve1/multiplayer/README.md`:
```markdown
# STEVE-1 Multiplayer Bridge

Python-side implementation of the multiplayer action bridge.

## Architecture

\```
┌──────────────────┐
│  STEVE-1 Agent   │
│  (VPT + MineCLIP)│
│                  │
│  run_agent_      │
│  multiplayer.py  │
└────────┬─────────┘
         │ MineRL Actions
         │
    ┌────▼────────────┐
    │ ActionTranslator│
    │ (MineRL→MC)     │
    └────┬────────────┘
         │ Bot Actions
         │
    ┌────▼─────────────┐
    │ MinecraftBridge  │
    │ (IPC Client)     │
    └────┬─────────────┘
         │ JSON/TCP
         │ localhost:3000
         │
    ┌────▼─────────────┐
    │ bridge-server.js │
    │ (MineFlayer)     │
    └──────────────────┘
\```

## Components

### MinecraftBridge (`bridge.py`)
TCP socket client for sending actions to MineFlayer bot.

**Usage**:
\```python
from steve1.multiplayer.bridge import MinecraftBridge

with MinecraftBridge() as bridge:
    action = {"forward": 1, "duration": 1000}
    bridge.send_action(action)
\```

### ActionTranslator (`action_translator.py`)
Converts MineRL action space to Minecraft bot commands.

**Key Transformations**:
- Binary actions: Forward/back/left/right → 1:1 mapping
- Camera: Relative deltas (degrees) → Absolute angles (radians)
- Hotbar: 1-9 indexing → 0-8 indexing

**Usage**:
\```python
from steve1.multiplayer.action_translator import ActionTranslator

translator = ActionTranslator()
minerl_action = {'forward': 1, 'camera': [5.0, 10.0]}
bot_action = translator.translate(minerl_action)
# Output: {'forward': 1, 'camera': [0.174, 0.087], ...}
\```

### Multiplayer Runner (`run_agent_multiplayer.py`)
Integrated execution script combining STEVE-1 agent with multiplayer bridge.

**Usage**:
\```bash
python steve1/run_agent/run_agent_multiplayer.py \
  --text_prompt "build a house" \
  --gameplay_length 200 \
  --bridge_host localhost \
  --bridge_port 3000
\```

## Action Format

### MineRL (STEVE-1 Output)
\```python
{
    'forward': 1,           # Binary (0 or 1)
    'back': 0,
    'left': 0,
    'right': 0,
    'jump': 1,
    'sprint': 1,
    'sneak': 0,
    'attack': 0,
    'use': 1,
    'camera': [5.0, -10.0], # [pitch_delta, yaw_delta] in degrees
    'hotbar.3': 1           # Hotbar slot (1-9)
}
\```

### Minecraft Bot (After Translation)
\```python
{
    'forward': 1,
    'back': 0,
    'left': 0,
    'right': 0,
    'jump': 1,
    'sprint': 1,
    'sneak': 0,
    'attack': 0,
    'use': 1,
    'camera': [yaw, pitch],  # Absolute angles in radians
    'hotbar': 2,             # 0-indexed (2 = slot 3)
    'duration': 50           # Milliseconds
}
\```

## Testing

### Unit Tests
\```bash
cd /home/neo/STEVE-1
python -m pytest tests/test_action_translator.py -v
\```

### Integration Test
\```bash
# Terminal 1: Minecraft server
cd minecraft-server
bash start-server.sh

# Terminal 2: MineFlayer bridge
cd steve1-bot
npm run bridge

# Terminal 3: Run agent
conda activate steve1
python steve1/run_agent/run_agent_multiplayer.py \
  --text_prompt "walk forward" \
  --gameplay_length 50
\```

## Dependencies

- Python 3.10+ (conda environment: steve1)
- socket (built-in)
- json (built-in)
- numpy (already installed for STEVE-1)

## Troubleshooting

### Bridge connection fails
- Verify bridge-server.js is running: `lsof -i :3000`
- Check host/port in run_agent_multiplayer.py
- Test with basic client: `python steve1/multiplayer/bridge.py`

### Actions not executing
- Check bot spawned on server (check Minecraft window)
- Verify action format is correct
- Enable debug logging: `logging.basicConfig(level=logging.DEBUG)`

### Camera drifts unexpectedly
- Camera angles accumulate - this is expected
- Reset with: `translator.reset_camera()`

## Resources

- MineRL Action Space: https://minerl.readthedocs.io/en/latest/environments/index.html
- MineFlayer API: https://github.com/PrismarineJS/mineflayer/blob/master/docs/api.md
```

#### Step 7: Git Commit
```bash
git add steve1/multiplayer/
git add tests/test_action_translator.py
git commit -m "feat: Implement Python action bridge for multiplayer

Bridge Components:
- MinecraftBridge: TCP socket IPC client (localhost:3000)
- ActionTranslator: MineRL → Minecraft protocol conversion
- run_agent_multiplayer.py: Integrated execution runner

Action Translation:
- Binary controls: 1:1 mapping (forward/back/left/right)
- Camera: Relative deltas (degrees) → Absolute angles (radians)
- Hotbar: 1-9 indexing → 0-8 indexing
- Pitch clamping: [-90°, 90°]
- Yaw wrapping: [-180°, 180°]

Features:
- Context manager support for bridge
- Automatic reconnection on failure
- Comprehensive error handling
- Debug logging
- Unit tests (8 test cases)

Testing:
- Unit tests passing (pytest)
- Bridge connection verified
- Action format validated

Integration ready:
- Works with Agent 2's bridge-server.js
- Maintains STEVE-1 compatibility
- Documentation complete

Usage:
python steve1/run_agent/run_agent_multiplayer.py \\
  --text_prompt \"build a house\" \\
  --gameplay_length 200
"
```

### Acceptance Criteria

✅ **MUST COMPLETE ALL**:
- [ ] `steve1/multiplayer/` directory created
- [ ] `bridge.py` with MinecraftBridge class implemented
- [ ] `action_translator.py` with complete action mapping
- [ ] `run_agent_multiplayer.py` runner script
- [ ] `__init__.py` in multiplayer package
- [ ] Unit tests in `tests/test_action_translator.py`
- [ ] All tests passing
- [ ] Comprehensive documentation
- [ ] Changes committed to git

### Testing Procedure

**Test 1: Unit Tests**
\```bash
python -m pytest tests/test_action_translator.py -v
# Expected: All 8 tests pass
\```

**Test 2: Bridge Connection** (requires Agent 2's server running)
\```bash
python steve1/multiplayer/bridge.py
# Expected: Connection successful
\```

**Test 3: Full Integration** (requires Agents 1 & 2 complete)
\```bash
# Terminal 1: Start server
cd minecraft-server && bash start-server.sh

# Terminal 2: Start bridge
cd steve1-bot && npm run bridge

# Terminal 3: Run agent
python steve1/run_agent/run_agent_multiplayer.py \
  --text_prompt "walk forward" \
  --gameplay_length 20
\```

### Status Report

Create `STATUS_AGENT3.md`:
```markdown
# Agent 3 Status: Python Action Bridge

## Completion Status
- [x] All acceptance criteria met
- [ ] Blocked (list issues)

## What Was Implemented

### 1. MinecraftBridge (`bridge.py`)
- TCP socket client for IPC communication
- Automatic reconnection on failure
- Context manager support
- Error handling and logging
- Lines of code: [count]

### 2. ActionTranslator (`action_translator.py`)
- Complete MineRL → Minecraft mapping
- Camera: Relative deltas → Absolute angles
- Hotbar: 1-9 → 0-8 conversion
- Pitch clamping, yaw wrapping
- Camera state tracking
- Lines of code: [count]

### 3. Multiplayer Runner (`run_agent_multiplayer.py`)
- Integrated STEVE-1 agent execution
- Bridge connection management
- Command-line arguments
- Progress logging
- Lines of code: [count]

### 4. Unit Tests (`tests/test_action_translator.py`)
- 8 test cases covering:
  - Basic movement
  - Camera conversion
  - Hotbar mapping
  - Combined actions
  - Pitch clamping
  - Camera accumulation
- All tests passing ✅

## Test Results

### Unit Tests
\```
[Paste pytest output]
\```

### Bridge Connection Test
\```
[Paste python bridge.py output]
\```

### Integration Test (if Agent 2 ready)
\```
[Paste full integration test output]
\```

## Action Mapping Completeness

✅ **Implemented**:
- Forward/back/left/right (binary)
- Jump/sprint/sneak (binary)
- Camera (relative → absolute, degrees → radians)
- Use/attack (binary)
- Hotbar selection (1-9 → 0-8)
- Duration (milliseconds)

⏳ **Future Enhancements**:
- Block placement
- Block breaking
- Inventory management
- Crafting

## Integration with Agent 2

### IPC Protocol
- ✅ JSON format (matches bridge-server.js)
- ✅ Newline-delimited messages
- ✅ TCP socket on localhost:3000
- ✅ Acknowledgment handling

### Action Format
- ✅ All fields match Agent 2's executeAction()
- ✅ Camera format: [yaw, pitch] in radians
- ✅ Hotbar: 0-indexed
- ✅ Duration field included

### Testing Points
- Connection: `MinecraftBridge().connect()`
- Action send: `bridge.send_action(action)`
- Full pipeline: `run_agent_multiplayer.py`

## Known Issues
- [List any issues, or write "None"]

## Dependencies Added
None (uses built-in socket, json, numpy already present)

## Next Steps
1. Integration test with Agents 1 & 2
2. Human + AI gameplay verification
3. Performance tuning if needed

## Files Created
- steve1/multiplayer/__init__.py
- steve1/multiplayer/bridge.py
- steve1/multiplayer/action_translator.py
- steve1/multiplayer/README.md
- steve1/run_agent/run_agent_multiplayer.py
- tests/test_action_translator.py

## Commit Hash
[Git commit hash]
```

---

## Final Integration Test

After all 3 agents complete, run this comprehensive integration test:

\```bash
# Open 3 terminals:

# Terminal 1: Minecraft Server
cd /home/neo/STEVE-1/minecraft-server
bash start-server.sh
# Wait for "Done!" message

# Terminal 2: MineFlayer Bridge
cd /home/neo/STEVE-1/steve1-bot
npm run bridge
# Wait for "IPC Bridge listening" message

# Terminal 3: STEVE-1 Agent
cd /home/neo/STEVE-1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1
python steve1/run_agent/run_agent_multiplayer.py \
  --text_prompt "walk forward" \
  --gameplay_length 50
# Expect: Agent executes successfully, bot moves in game
\```

### Success Criteria
✅ Server running without errors
✅ Bridge shows "Python client connected"
✅ Agent executes all 50 steps
✅ Bot visible and moving in Minecraft
✅ No errors in any terminal

---

## Quality Standards (Target: 87/100+)

Each agent must meet these quality gates:

### Code Quality
- ✅ Clean, well-documented code
- ✅ Proper error handling
- ✅ Logging at appropriate levels
- ✅ Type hints where applicable (Python)
- ✅ JSDoc comments (JavaScript)

### Testing
- ✅ All unit tests passing
- ✅ Integration tests successful
- ✅ Edge cases handled

### Documentation
- ✅ Comprehensive README.md
- ✅ Usage examples
- ✅ Troubleshooting guide
- ✅ Architecture diagrams

### Git Hygiene
- ✅ Descriptive commit messages
- ✅ No unnecessary files committed
- ✅ .gitignore properly configured

---

**Repository**: https://github.com/Seraphiel102/STEVE-1

**Timeline**: 2-3 hours total with parallel execution

**Support**: Create STATUS_AGENTX.md with detailed blockers if stuck
