# STEVE-1 Multiplayer Bridge

Python-side components for running STEVE-1 agent in multiplayer Minecraft servers via MineFlayer bridge.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  STEVE-1 Python Side                     │
│                                                          │
│  ┌────────────────────────────────────────────────┐    │
│  │  run_agent_multiplayer.py                      │    │
│  │  - Loads STEVE-1 agent + MineCLIP + prior      │    │
│  │  - Encodes text prompt to embedding            │    │
│  │  - Main execution loop                         │    │
│  └───────┬──────────────────────────────────┬─────┘    │
│          │                                   │          │
│          ▼                                   ▼          │
│  ┌──────────────┐                   ┌──────────────┐   │
│  │ MineDojo Env │                   │    STEVE-1   │   │
│  │              │                   │    Agent     │   │
│  │  - Local     │◄──────────────────│  (VPT +      │   │
│  │    simulation│  obs              │   MineCLIP)  │   │
│  │  - Provides  │                   │              │   │
│  │    POV       │                   │  MineRL      │   │
│  │    frames    │                   │  actions     │   │
│  └──────────────┘                   └──────┬───────┘   │
│                                            │            │
│                                            ▼            │
│                                    ┌──────────────┐    │
│                                    │   Action     │    │
│                                    │  Translator  │    │
│                                    │              │    │
│                                    │  MineRL →    │    │
│                                    │  Minecraft   │    │
│                                    └──────┬───────┘    │
│                                           │            │
│                                           ▼            │
│                                    ┌──────────────┐    │
│                                    │  Minecraft   │    │
│                                    │   Bridge     │    │
│                                    │              │    │
│                                    │  TCP Socket  │    │
│                                    └──────┬───────┘    │
└───────────────────────────────────────────┼────────────┘
                                            │
                                            │ JSON over TCP
                                            │ (localhost:3000)
                                            │
                                            ▼
                                    ┌──────────────┐
                                    │  MineFlayer  │
                                    │    Bridge    │
                                    │   Server     │
                                    │  (Node.js)   │
                                    └──────┬───────┘
                                           │
                                           ▼
                                    ┌──────────────┐
                                    │  Minecraft   │
                                    │    Server    │
                                    │  (Paper)     │
                                    └──────────────┘
```

## Components

### 1. MinecraftBridge (`bridge.py`)

TCP socket client for communicating with MineFlayer bridge server.

**Features**:
- Automatic reconnection on failure
- Context manager support (`with` statement)
- JSON-based message protocol
- Configurable timeout and connection parameters

**Usage**:
```python
from steve1.multiplayer.bridge import MinecraftBridge

# Basic usage
bridge = MinecraftBridge(host='localhost', port=3000)
if bridge.connect():
    action = {'forward': 1, 'camera': [0.0, 0.0]}
    bridge.send_action(action)
    bridge.close()

# Context manager (recommended)
with MinecraftBridge() as bridge:
    bridge.send_action(action)
```

**Methods**:
- `connect()`: Establish connection to bridge server
- `send_action(action_dict)`: Send bot action to server
- `close()`: Close connection and cleanup

### 2. ActionTranslator (`action_translator.py`)

Translates MineRL action space to Minecraft protocol commands.

**Key Translations**:

| MineRL Action | Type | Minecraft Bot Action | Notes |
|---------------|------|---------------------|-------|
| `forward: 1` | Binary | `forward: 1` | Direct 1:1 mapping |
| `back: 1` | Binary | `back: 1` | Direct 1:1 mapping |
| `left: 1` | Binary | `left: 1` | Direct 1:1 mapping |
| `right: 1` | Binary | `right: 1` | Direct 1:1 mapping |
| `jump: 1` | Binary | `jump: 1` | Direct 1:1 mapping |
| `sprint: 1` | Binary | `sprint: 1` | Direct 1:1 mapping |
| `sneak: 1` | Binary | `sneak: 1` | Direct 1:1 mapping |
| `camera: [pitch_Δ, yaw_Δ]` | Float[] | `camera: [yaw, pitch]` | Relative → Absolute (radians) |
| `use: 1` | Binary | `use: 1` | Direct 1:1 mapping |
| `attack: 1` | Binary | `attack: 1` | Direct 1:1 mapping |
| `hotbar.N: 1` (1-9) | Binary | `hotbar: N-1` (0-8) | Index conversion |

**Camera Conversion Details**:
- **Input**: Relative deltas in degrees `[pitch_delta, yaw_delta]`
- **Output**: Absolute angles in radians `[yaw, pitch]`
- **Pitch clamping**: `[-90°, 90°]` (vertical look limit)
- **Yaw wrapping**: `[-180°, 180°]` (horizontal wrap-around)

**Usage**:
```python
from steve1.multiplayer.action_translator import ActionTranslator

translator = ActionTranslator(tick_duration_ms=50)

# MineRL action from STEVE-1 agent
minerl_action = {
    'forward': 1,
    'camera': [5.0, 10.0],  # Look up 5°, right 10°
    'attack': 1
}

# Translate to bot action
bot_action = translator.translate(minerl_action)
# {
#   'forward': 1,
#   'camera': [0.174, 0.087],  # Radians (accumulated)
#   'attack': 1,
#   'duration': 50
# }

# Reset camera tracking
translator.reset_camera()
```

### 3. Multiplayer Runner (`run_agent_multiplayer.py`)

Main execution script that integrates all components.

**Usage**:
```bash
# Basic usage (walk forward for 100 steps)
python steve1/run_agent/run_agent_multiplayer.py \
  --text_prompt "walk forward" \
  --gameplay_length 100

# Custom model/weights
python steve1/run_agent/run_agent_multiplayer.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --text_prompt "build a house" \
  --gameplay_length 200

# Custom bridge connection
python steve1/run_agent/run_agent_multiplayer.py \
  --bridge_host 192.168.1.100 \
  --bridge_port 3001 \
  --text_prompt "mine diamonds"
```

**Arguments**:
- `--in_model`: Path to VPT model file (default: `data/weights/vpt/2x.model`)
- `--in_weights`: Path to STEVE-1 weights (default: `data/weights/steve1/steve1.weights`)
- `--prior_weights`: Path to prior weights (default: `data/weights/steve1/steve1_prior.pt`)
- `--text_prompt`: Text instruction for agent (default: `"walk forward"`)
- `--gameplay_length`: Number of steps to execute (default: `100`)
- `--bridge_host`: Bridge server hostname (default: `localhost`)
- `--bridge_port`: Bridge server port (default: `3000`)
- `--cond_scale`: Conditioning scale for agent (default: `6.0`)

## Action Format Specification

### MineRL Action Format (Input)
```python
{
    # Movement (binary: 0 or 1)
    'forward': 1,
    'back': 0,
    'left': 1,
    'right': 0,
    'jump': 1,
    'sprint': 0,
    'sneak': 1,

    # Camera (float: degrees, relative deltas)
    'camera': [pitch_delta, yaw_delta],  # e.g., [5.0, -10.0]

    # Actions (binary: 0 or 1)
    'use': 1,
    'attack': 0,

    # Hotbar (binary: 0 or 1, only one should be 1)
    'hotbar.1': 0,
    'hotbar.2': 1,
    'hotbar.3': 0,
    # ... up to hotbar.9
}
```

### Bot Action Format (Output)
```python
{
    # Movement (binary: 0 or 1)
    'forward': 1,
    'back': 0,
    'left': 1,
    'right': 0,
    'jump': 1,
    'sprint': 0,
    'sneak': 1,

    # Camera (float: radians, absolute angles)
    'camera': [yaw, pitch],  # e.g., [0.174, -0.087]

    # Actions (binary: 0 or 1)
    'use': 1,
    'attack': 0,

    # Hotbar (integer: 0-8)
    'hotbar': 1,  # Slot index (0 = first slot)

    # Duration (integer: milliseconds)
    'duration': 50  # How long to hold this action
}
```

## Testing

### Unit Tests

Run the comprehensive test suite:
```bash
cd /home/user/STEVE-1

# Run all tests
python -m pytest tests/test_action_translator.py -v

# Run specific test
python -m pytest tests/test_action_translator.py::TestActionTranslator::test_camera_pitch_clamping -v

# Run with coverage
python -m pytest tests/test_action_translator.py --cov=steve1.multiplayer --cov-report=html
```

**Test Coverage**:
- ✅ Movement key direct mapping
- ✅ Camera relative → absolute conversion
- ✅ Camera pitch clamping ([-90°, 90°])
- ✅ Camera yaw wrapping ([-180°, 180°])
- ✅ Hotbar indexing conversion (1-9 → 0-8)
- ✅ Hotbar priority (first non-zero)
- ✅ Use/attack action mapping
- ✅ Empty action default values
- ✅ Camera reset functionality
- ✅ NumPy array camera input
- ✅ Complex action combinations
- ✅ Tick duration preservation

### Integration Testing

**Test 1: Bridge Connection**
```bash
# Terminal 1: Start bridge server (Node.js side)
cd steve1-bot
npm run bridge

# Terminal 2: Test connection
python -c "
from steve1.multiplayer.bridge import MinecraftBridge
bridge = MinecraftBridge()
if bridge.connect():
    print('✅ Connection successful!')
    bridge.close()
else:
    print('❌ Connection failed')
"
```

**Test 2: Full Multiplayer Pipeline**
```bash
# Terminal 1: Minecraft server
cd minecraft-server
java -Xmx2G -jar paper-1.18.2.jar nogui

# Terminal 2: Bridge server
cd steve1-bot
npm run bridge

# Terminal 3: STEVE-1 agent
cd STEVE-1
python steve1/run_agent/run_agent_multiplayer.py \
  --text_prompt "walk forward" \
  --gameplay_length 20

# Terminal 4: Human player (optional)
# Connect to localhost:25565 via Minecraft client
```

## Troubleshooting

### Connection Refused
**Error**: `❌ Failed to connect to bridge: [Errno 111] Connection refused`

**Solutions**:
1. Ensure bridge server is running: `cd steve1-bot && npm run bridge`
2. Check port availability: `netstat -tuln | grep 3000`
3. Verify firewall settings: `sudo ufw allow 3000/tcp`

### Invalid Action Format
**Error**: Actions not executing on server

**Solutions**:
1. Check action translator output: Set logging to DEBUG
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```
2. Verify JSON encoding: Actions must be JSON-serializable
3. Check bridge server logs for parsing errors

### Camera Drift
**Issue**: Bot camera drifts over time

**Solutions**:
1. Verify camera accumulation logic
2. Reset camera periodically: `translator.reset_camera()`
3. Check for NaN values in camera deltas

### Performance Issues
**Issue**: High latency or stuttering

**Solutions**:
1. Reduce `gameplay_length` for testing
2. Increase `tick_duration_ms` (e.g., 100ms)
3. Run bridge on same machine (localhost)
4. Check MineDojo simulation performance

## Known Limitations

1. **Dual Simulation**: STEVE-1 runs in local MineDojo while bot exists on server
   - Visual observations from MineDojo
   - Actions executed on server
   - State synchronization required for complex tasks

2. **Network Latency**: TCP socket introduces ~5-50ms delay
   - Acceptable for building/exploration
   - Not suitable for PvP or precise platforming

3. **No State Feedback**: Currently one-way communication (Python → Node.js)
   - Bot state not sent back to STEVE-1
   - Future enhancement: bidirectional communication

4. **Inventory Desync**: MineDojo inventory ≠ Server inventory
   - Agent decisions based on local state
   - May attempt invalid actions

## Future Enhancements

- [ ] Bidirectional communication (receive server state)
- [ ] Inventory synchronization
- [ ] Position synchronization
- [ ] Action queue for smoother execution
- [ ] Async/await pattern for non-blocking I/O
- [ ] WebSocket protocol (instead of raw TCP)
- [ ] Action acknowledgment/confirmation
- [ ] Error recovery strategies

## References

- **STEVE-1 Paper**: https://arxiv.org/abs/2306.00937
- **MineRL Documentation**: https://minerl.readthedocs.io/
- **MineFlayer API**: https://github.com/PrismarineJS/mineflayer/blob/master/docs/api.md
- **Minecraft Protocol**: https://wiki.vg/Protocol

## License

See main repository LICENSE file.
