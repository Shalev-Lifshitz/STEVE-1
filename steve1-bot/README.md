# STEVE-1 MineFlayer Bot

MineFlayer bot client that enables STEVE-1 AI agent to play on multiplayer Minecraft servers. This bot acts as an IPC bridge between STEVE-1's Python code and the Minecraft server.

## Architecture

```
STEVE-1 Python Agent → TCP Socket (port 3000) → Node.js Bridge → MineFlayer Bot → Minecraft Server
```

The bot receives JSON-encoded actions from STEVE-1's Python code via TCP socket and executes them on the Minecraft server using the MineFlayer library.

## Prerequisites

- Node.js v23.11.0 (or compatible version)
- npm 11.3.0+
- Minecraft 1.18.2 server running on localhost:25565
- STEVE-1 Python environment (for integration)

## Installation

```bash
cd steve1-bot
npm install
```

This installs:
- `mineflayer ^4.20.1` - Minecraft bot framework

## Usage

### 1. Test Server Connection

Verify the Minecraft server is running and accessible:

```bash
npm test
```

Expected output:
```
✅ Connection successful!
Position: Vec3 { x: 0, y: 64, z: 0 }
Health: 20/20
Gamemode: creative
✅ Test passed - disconnecting...
```

### 2. Basic Bot (Manual Control)

Run the basic bot with simple chat responses:

```bash
npm start
```

The bot will:
- Connect to localhost:25565 as "STEVE-1-AI"
- Announce itself in chat
- Respond to "hello steve" and "status" messages
- Execute simple commands like "jump"

### 3. IPC Bridge Server (Production)

Run the full IPC bridge for STEVE-1 integration:

```bash
npm run bridge
```

The bridge will:
- Connect bot to Minecraft server
- Listen on localhost:3000 for Python client connections
- Execute actions received from STEVE-1
- Send acknowledgments and state updates back

## IPC Protocol Specification

### Connection

- **Protocol**: TCP Socket
- **Host**: localhost
- **Port**: 3000
- **Format**: Newline-delimited JSON

### Message Types

#### 1. Action Message (Python → Node.js)

```json
{
  "type": "action",
  "data": {
    "forward": true,
    "jump": false,
    "camera": [1.57, 0.0],
    "hotbar": 0
  }
}
```

**Response**:
```json
{
  "status": "ok",
  "action": { ... }
}
```

#### 2. Get State Message (Python → Node.js)

```json
{
  "type": "get_state"
}
```

**Response**:
```json
{
  "status": "ok",
  "state": {
    "ready": true,
    "position": { "x": 100.5, "y": 64.0, "z": 200.3 },
    "health": 20,
    "food": 20,
    "yaw": 1.57,
    "pitch": 0.0,
    "gameMode": "creative",
    "heldItem": "diamond_pickaxe"
  }
}
```

#### 3. Ping Message (Python → Node.js)

```json
{
  "type": "ping"
}
```

**Response**:
```json
{
  "status": "ok",
  "message": "pong"
}
```

### Action Fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `forward` | boolean | Move forward | `true` |
| `back` | boolean | Move backward | `true` |
| `left` | boolean | Strafe left | `true` |
| `right` | boolean | Strafe right | `true` |
| `jump` | boolean | Jump | `true` |
| `sprint` | boolean | Sprint | `true` |
| `sneak` | boolean | Sneak/crouch | `true` |
| `camera` | [yaw, pitch] | Camera rotation (radians) | `[1.57, 0.0]` |
| `use` | boolean | Use item (right-click) | `true` |
| `attack` | boolean | Attack (left-click) | `true` |
| `hotbar` | int | Hotbar slot (0-8) | `0` |
| `chat` | string | Send chat message | `"Hello!"` |
| `duration` | int | Duration in ms for timed actions | `100` |

### Legacy Format (Backwards Compatible)

For backwards compatibility, you can send actions directly without wrapping in a message type:

```json
{
  "forward": true,
  "jump": true,
  "camera": [1.57, 0.0]
}
```

This will be treated as an action message automatically.

## Python Client Example

```python
import socket
import json
import time

class MinecraftBridge:
    def __init__(self, host='localhost', port=3000):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((host, port))
        self.buffer = ''

    def send_action(self, action_dict):
        """Send action to Minecraft bot"""
        message = {
            'type': 'action',
            'data': action_dict
        }
        self.sock.sendall(json.dumps(message).encode() + b'\n')

    def get_state(self):
        """Request current bot state"""
        message = {'type': 'get_state'}
        self.sock.sendall(json.dumps(message).encode() + b'\n')
        return self.receive()

    def receive(self):
        """Receive response from bridge"""
        while '\n' not in self.buffer:
            data = self.sock.recv(4096)
            if not data:
                return None
            self.buffer += data.decode()

        line, self.buffer = self.buffer.split('\n', 1)
        return json.loads(line)

    def close(self):
        self.sock.close()

# Example usage
if __name__ == '__main__':
    bridge = MinecraftBridge()

    # Walk forward for 1 second
    bridge.send_action({'forward': True, 'duration': 1000})
    print(bridge.receive())

    # Jump
    bridge.send_action({'jump': True})
    print(bridge.receive())

    # Get current position
    state = bridge.get_state()
    print(f"Position: {state['state']['position']}")

    bridge.close()
```

## STEVE-1 Integration

To integrate with STEVE-1's action space, map MineRL actions to bot actions:

| MineRL Action | Bot Action |
|---------------|------------|
| `attack: 1` | `{"attack": true}` |
| `back: 1` | `{"back": true}` |
| `forward: 1` | `{"forward": true}` |
| `jump: 1` | `{"jump": true}` |
| `left: 1` | `{"left": true}` |
| `right: 1` | `{"right": true}` |
| `sneak: 1` | `{"sneak": true}` |
| `sprint: 1` | `{"sprint": true}` |
| `use: 1` | `{"use": true}` |
| `camera: [pitch, yaw]` | `{"camera": [yaw, pitch]}` |
| `hotbar.N: 1` | `{"hotbar": N-1}` |

### STEVE-1 Bridge Integration (Agent 3's Task)

Create `steve1/multiplayer/minecraft_bridge.py`:

```python
from steve1.multiplayer.minecraft_bridge import MinecraftBridge

bridge = MinecraftBridge()

# In STEVE-1's action loop:
for step in range(num_steps):
    # Get action from VPT agent
    minerl_action = agent.get_action(obs)

    # Convert to bot format
    bot_action = {
        'forward': bool(minerl_action.get('forward', 0)),
        'back': bool(minerl_action.get('back', 0)),
        'left': bool(minerl_action.get('left', 0)),
        'right': bool(minerl_action.get('right', 0)),
        'jump': bool(minerl_action.get('jump', 0)),
        'sprint': bool(minerl_action.get('sprint', 0)),
        'sneak': bool(minerl_action.get('sneak', 0)),
        'attack': bool(minerl_action.get('attack', 0)),
        'use': bool(minerl_action.get('use', 0)),
    }

    # Camera (swap pitch/yaw for Minecraft)
    if 'camera' in minerl_action:
        pitch, yaw = minerl_action['camera']
        bot_action['camera'] = [yaw, pitch]

    # Hotbar
    for i in range(9):
        if minerl_action.get(f'hotbar.{i+1}', 0):
            bot_action['hotbar'] = i
            break

    # Send to Minecraft
    bridge.send_action(bot_action)
    response = bridge.receive()

    # Continue with MineDojo simulation for observations
    obs, reward, done, info = env.step(minerl_action)
```

## Testing

### Manual Testing

1. Start Minecraft server:
   ```bash
   cd ../minecraft-server
   bash start-server.sh
   ```

2. Start bridge server:
   ```bash
   npm run bridge
   ```

3. Connect Python client:
   ```bash
   python test-client.py
   ```

4. Join as human player and observe bot actions

### IPC Testing with netcat

```bash
# In terminal 1: Start bridge
npm run bridge

# In terminal 2: Send test action
echo '{"type":"action","data":{"forward":true,"jump":true}}' | nc localhost 3000

# Expected response:
# {"status":"ok","action":{"forward":true,"jump":true}}
```

## Troubleshooting

### Bot won't connect

- Verify Minecraft server is running: `netstat -an | grep 25565`
- Check server version matches: 1.18.2
- Ensure `online-mode=false` in server.properties
- Check server logs for connection attempts

### IPC connection fails

- Verify port 3000 is not in use: `netstat -an | grep 3000`
- Check firewall settings
- Ensure bridge server started successfully
- Look for error messages in bridge logs

### Actions not executing

- Verify bot is in `spawn` state (check logs for "Bot ready")
- Ensure JSON format is valid
- Check for error responses from bridge
- Verify action fields match protocol specification

### Bot is kicked

- Check server whitelist settings
- Verify username is allowed
- Check server logs for kick reason
- Ensure bot behavior matches server rules

## File Structure

```
steve1-bot/
├── bot.js              # Basic bot with chat responses
├── bridge-server.js    # IPC bridge server (production)
├── test-connection.js  # Server connectivity test
├── package.json        # Node.js dependencies
├── package-lock.json   # Locked dependency versions
├── node_modules/       # Installed packages
└── README.md           # This file
```

## Next Steps (Agent 3)

Agent 3 will create the Python-side bridge:

1. Create `steve1/multiplayer/minecraft_bridge.py`
2. Implement action translation from MineRL to bot format
3. Modify `run_agent.py` to use multiplayer mode
4. Test end-to-end: STEVE-1 → Python bridge → Node.js bridge → Minecraft

## Resources

- **MineFlayer**: https://github.com/PrismarineJS/mineflayer
- **MineFlayer Docs**: https://mineflayer.prismarine.js.org/
- **MineRL Action Space**: https://minerl.readthedocs.io/en/latest/tutorials/action_space.html
- **STEVE-1 Paper**: https://arxiv.org/abs/2306.00937

## License

MIT

## Contact

Part of the STEVE-1 Multiplayer Voice Chat project.
