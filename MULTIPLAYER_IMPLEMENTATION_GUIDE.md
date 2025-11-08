# Multiplayer Implementation Guide

## Overview

STEVE-1 uses MineDojo/Malmo which spawns **local Minecraft instances**. For multiplayer, we need to bridge the AI's actions to a **vanilla Minecraft server** where humans can join.

## Architecture Options

### Option 1: MineFlayer Bridge (Recommended)
**Complexity**: Medium | **Compatibility**: Excellent | **Community**: Strong

```
STEVE-1 (MineDojo) → Action Bridge → MineFlayer Bot → Minecraft Server ← Human Player
```

**Pros**:
- MineFlayer is mature and well-maintained
- Full vanilla Minecraft protocol support
- Excellent documentation and community
- Works with any Minecraft server (Vanilla, Paper, Spigot)

**Cons**:
- Requires Node.js runtime
- Python ↔ JavaScript IPC needed
- Slight latency from bridging

**Implementation**:
1. STEVE-1 generates actions in MineDojo (local simulation)
2. Python bridge captures actions from VPT agent
3. Send actions to Node.js MineFlayer bot via IPC (socket/queue)
4. MineFlayer executes actions on server
5. Capture server state and send back to STEVE-1

### Option 2: pyCraft/quarry (Pure Python)
**Complexity**: Medium-High | **Compatibility**: Good | **Community**: Moderate

```
STEVE-1 (MineDojo) → Action Bridge → pyCraft Bot → Minecraft Server ← Human Player
```

**Pros**:
- Pure Python (no Node.js needed)
- Direct integration with STEVE-1 code
- Lower latency potential

**Cons**:
- Less mature than MineFlayer
- Protocol updates may lag behind Minecraft versions
- Smaller community for support

### Option 3: Hybrid Simulation
**Complexity**: High | **Compatibility**: Limited | **Community**: None

Keep STEVE-1 in local MineDojo but mirror human player actions into local environment.

**Pros**:
- No bot protocol needed
- Full MineDojo features available

**Cons**:
- Human can't see AI in real Minecraft
- Defeats purpose of "playing together"
- Complex state synchronization

## Recommended Approach: MineFlayer Bridge

### Phase 1: Setup Infrastructure

#### 1.1 Install Minecraft Server (Paper)
```bash
# Create server directory
mkdir -p minecraft-server && cd minecraft-server

# Download Paper 1.18.2
wget https://api.papermc.io/v2/projects/paper/versions/1.18.2/builds/388/downloads/paper-1.18.2-388.jar

# Run server (accept EULA first)
java -Xmx2G -Xms1G -jar paper-1.18.2-388.jar nogui
```

Configure `server.properties`:
```
online-mode=false  # For local testing
gamemode=creative  # Match STEVE-1 capabilities
difficulty=peaceful
```

#### 1.2 Install MineFlayer
```bash
# Create bot directory
mkdir -p steve1-bot && cd steve1-bot

# Initialize Node.js project
npm init -y

# Install MineFlayer
npm install mineflayer
```

#### 1.3 Create Simple Bot Test
```javascript
// bot.js
const mineflayer = require('mineflayer');

const bot = mineflayer.createBot({
  host: 'localhost',
  port: 25565,
  username: 'STEVE-1-AI',
  version: '1.18.2'
});

bot.on('spawn', () => {
  console.log('✅ STEVE-1 bot connected to server!');
});

bot.on('chat', (username, message) => {
  if (username === bot.username) return;
  console.log(`${username}: ${message}`);
});
```

Run test:
```bash
node bot.js
```

### Phase 2: Build Action Bridge

#### 2.1 Create IPC Communication

**Python Side** (`steve1/multiplayer/bridge.py`):
```python
import socket
import json

class MinecraftBridge:
    def __init__(self, host='localhost', port=3000):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((host, port))

    def send_action(self, action_dict):
        """Send STEVE-1 action to MineFlayer bot"""
        message = json.dumps(action_dict)
        self.sock.sendall(message.encode() + b'\n')

    def receive_state(self):
        """Receive server state from bot"""
        data = self.sock.recv(4096)
        if data:
            return json.loads(data.decode())
        return None
```

**Node.js Side** (`steve1-bot/bridge-server.js`):
```javascript
const net = require('net');
const mineflayer = require('mineflayer');

const bot = mineflayer.createBot({
  host: 'localhost',
  port: 25565,
  username: 'STEVE-1-AI',
  version: '1.18.2'
});

// IPC server to receive actions from Python
const server = net.createServer((socket) => {
  console.log('Python client connected');

  socket.on('data', (data) => {
    const actions = data.toString().split('\n').filter(Boolean);

    actions.forEach(actionStr => {
      const action = JSON.parse(actionStr);
      executeAction(bot, action);
    });
  });
});

function executeAction(bot, action) {
  // Map STEVE-1 actions to Minecraft bot actions
  if (action.forward) bot.setControlState('forward', true);
  if (action.back) bot.setControlState('back', true);
  if (action.left) bot.setControlState('left', true);
  if (action.right) bot.setControlState('right', true);
  if (action.jump) bot.setControlState('jump', true);
  if (action.sprint) bot.setControlState('sprint', true);
  if (action.sneak) bot.setControlState('sneak', true);

  // Camera movements
  if (action.camera) {
    bot.look(action.camera[0], action.camera[1], true);
  }

  // Use/attack
  if (action.use) bot.activateItem();
  if (action.attack) bot.attack(bot.entity);
}

server.listen(3000, () => {
  console.log('Bridge server listening on port 3000');
});
```

#### 2.2 Modify STEVE-1 Agent Runner

In `steve1/run_agent/run_agent_multiplayer.py`:
```python
from steve1.multiplayer.bridge import MinecraftBridge

def run_agent_multiplayer(agent, env, bridge, num_steps=1000):
    """Run STEVE-1 agent with multiplayer bridge"""

    # Connect to Minecraft server bridge
    bridge.connect()

    obs = env.reset()

    for step in range(num_steps):
        # Get action from STEVE-1 VPT agent
        minerl_action = agent.get_action(obs)

        # Send action to Minecraft server via bridge
        bridge.send_action(minerl_action)

        # Execute locally in MineDojo for observation
        obs, reward, done, info = env.step(minerl_action)

        if done:
            obs = env.reset()

    bridge.close()
```

### Phase 3: Action Translation Layer

Map MineRL action space to Minecraft protocol:

| MineRL Action | Minecraft Protocol |
|---------------|-------------------|
| `forward: 1` | `setControlState('forward', true)` |
| `camera: [pitch, yaw]` | `look(yaw, pitch)` |
| `attack: 1` | `attack()` or `swingArm()` |
| `use: 1` | `activateItem()` |
| `jump: 1` | `setControlState('jump', true)` |
| `hotbar.N: 1` | `bot.setQuickBarSlot(N-1)` |

### Phase 4: State Synchronization

Challenges to address:
1. **Position Sync**: STEVE-1 simulates locally, bot exists on server
   - **Solution**: Use server position as ground truth
2. **Inventory Sync**: Two separate inventories
   - **Solution**: Mirror server inventory to MineDojo (observation only)
3. **World State**: Server world ≠ MineDojo world
   - **Solution**: Use server state for decisions, MineDojo for visual processing

### Phase 5: Testing Protocol

1. **Solo Bot Test**:
   ```bash
   # Terminal 1: Start Minecraft server
   cd minecraft-server && java -jar paper-1.18.2-388.jar

   # Terminal 2: Start bridge server
   cd steve1-bot && node bridge-server.js

   # Terminal 3: Run STEVE-1 in multiplayer mode
   cd STEVE-1
   python steve1/run_agent/run_agent_multiplayer.py --text_prompt "walk forward"
   ```

2. **Human + AI Test**:
   - Human joins server via Minecraft client
   - Observe AI bot spawning and executing actions
   - Test voice commands → AI actions

## Alternative: Simpler Prototype (Week 1)

For rapid proof-of-concept, use **direct keyboard control**:

```python
# steve1/multiplayer/keyboard_bridge.py
import pyautogui
import time

class KeyboardBridge:
    """Send STEVE-1 actions as keyboard inputs to Minecraft client"""

    def send_action(self, action):
        # Press keys based on action dict
        if action['forward']:
            pyautogui.keyDown('w')
        else:
            pyautogui.keyUp('w')

        # Mouse movement for camera
        if 'camera' in action:
            pyautogui.moveRel(action['camera'][0] * 10,
                            action['camera'][1] * 10)
```

**Pros**: Zero protocol knowledge needed, works immediately
**Cons**: Requires Minecraft window focus, very hacky, not production-ready

## Next Steps

1. ✅ Set up local Paper server
2. ✅ Create basic MineFlayer bot
3. ✅ Test bot connection
4. 🔲 Build Python ↔ Node.js IPC bridge
5. 🔲 Implement action translation
6. 🔲 Test STEVE-1 → Server pipeline
7. 🔲 Add human player and test multiplayer
8. 🔲 Move to voice chat integration

## References

- **MineFlayer**: https://github.com/PrismarineJS/mineflayer
- **MineFlayer Examples**: https://github.com/PrismarineJS/mineflayer/tree/master/examples
- **pyCraft**: https://github.com/ammaraskar/pyCraft
- **Paper Server**: https://papermc.io/
- **Minecraft Protocol**: https://wiki.vg/Protocol
