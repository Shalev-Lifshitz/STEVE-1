# Browser Agent Prompts for STEVE-1 Multiplayer

Use these prompts to deploy 3 browser agents working in parallel on the multiplayer implementation.

**Repository**: https://github.com/Shalev-Lifshitz/STEVE-1

---

## Agent 1: Minecraft Server Setup Specialist

**Goal**: Set up and configure the Paper Minecraft server for multiplayer testing

**Prompt**:
```
You are working on the STEVE-1 Multiplayer Voice Chat project. Your specific task is to set up the Minecraft server infrastructure.

Repository: https://github.com/Shalev-Lifshitz/STEVE-1

Read the following files to understand the project:
- README.md
- STATUS.md
- MULTIPLAYER_IMPLEMENTATION_GUIDE.md (focus on Phase 1, Section 1.1)

Your task:
1. Create the minecraft-server/ directory structure
2. Download Paper 1.18.2 (build 388) from https://api.papermc.io/v2/projects/paper/versions/1.18.2/builds/388/downloads/paper-1.18.2-388.jar
3. Create a startup script: start-server.sh
4. Configure server.properties with these settings:
   - online-mode=false (for local testing)
   - gamemode=creative
   - difficulty=peaceful
   - max-players=10
   - server-port=25565
5. Accept the EULA by creating eula.txt with eula=true
6. Test the server starts successfully
7. Create a README.md in minecraft-server/ with setup and usage instructions
8. Commit your changes with message: "feat: Set up Paper 1.18.2 Minecraft server for multiplayer"

Important notes:
- Java is already installed (OpenJDK 21)
- Use absolute paths
- Test that the server starts without errors
- Document any issues encountered

When complete, create a STATUS_AGENT1.md file summarizing what you accomplished and any blockers.
```

---

## Agent 2: MineFlayer Bot Client Developer

**Goal**: Set up MineFlayer bot client and create basic connection test

**Prompt**:
```
You are working on the STEVE-1 Multiplayer Voice Chat project. Your specific task is to set up the MineFlayer bot client.

Repository: https://github.com/Shalev-Lifshitz/STEVE-1

Read the following files to understand the project:
- README.md
- STATUS.md
- MULTIPLAYER_IMPLEMENTATION_GUIDE.md (focus on Phase 1, Sections 1.2 and 1.3)

Your task:
1. Create the steve1-bot/ directory structure
2. Initialize Node.js project with npm init -y
3. Install mineflayer: npm install mineflayer
4. Create bot.js with basic connection test (see implementation guide)
5. Create bridge-server.js skeleton for IPC server (see implementation guide)
6. Create package.json scripts:
   - "start": "node bot.js"
   - "bridge": "node bridge-server.js"
7. Create a comprehensive README.md in steve1-bot/ with:
   - Installation instructions
   - Usage examples
   - Architecture diagram
8. Test bot connection (requires Minecraft server from Agent 1)
9. Add steve1-bot/node_modules/ to .gitignore
10. Commit your changes with message: "feat: Add MineFlayer bot client with IPC bridge skeleton"

Important notes:
- Node.js v23.11.0 and npm 11.3.0 are available
- The bot will connect to localhost:25565
- Bot username should be "STEVE-1-AI"
- Document the IPC protocol design

When complete, create a STATUS_AGENT2.md file summarizing what you accomplished, including:
- Whether bot successfully connected to server
- Any issues encountered
- Next steps for IPC bridge implementation
```

---

## Agent 3: Python Action Bridge Architect

**Goal**: Design and implement the Python side of the action bridge

**Prompt**:
```
You are working on the STEVE-1 Multiplayer Voice Chat project. Your specific task is to build the Python action bridge that connects STEVE-1 to the MineFlayer bot.

Repository: https://github.com/Shalev-Lifshitz/STEVE-1

Read the following files to understand the project:
- README.md
- STATUS.md
- MULTIPLAYER_IMPLEMENTATION_GUIDE.md (focus on Phase 2 and Phase 3)
- steve1/utils/minedojo_wrapper.py (to understand current action format)

Your task:
1. Create steve1/multiplayer/ directory structure
2. Implement steve1/multiplayer/bridge.py with MinecraftBridge class (see implementation guide)
   - send_action(action_dict) method
   - receive_state() method
   - Proper socket connection handling
3. Implement steve1/multiplayer/action_translator.py to map MineRL actions to Minecraft protocol
   - Map all MineRL action keys to Minecraft bot commands
   - Handle camera movements (pitch/yaw conversion)
   - Handle hotbar selections
4. Create steve1/run_agent/run_agent_multiplayer.py (see implementation guide)
   - Integrate with existing STEVE-1 agent runner
   - Add bridge connection logic
5. Create comprehensive documentation:
   - steve1/multiplayer/README.md explaining the bridge architecture
   - Action mapping table
   - Usage examples
6. Write unit tests for action translation in tests/test_action_translator.py
7. Commit your changes with message: "feat: Implement Python action bridge for multiplayer"

Important notes:
- Use socket-based IPC (localhost:3000)
- JSON protocol for action messages
- Maintain compatibility with existing STEVE-1 agent
- Handle connection errors gracefully
- Document the action format clearly for integration with Agent 2's bridge-server.js

When complete, create a STATUS_AGENT3.md file summarizing:
- What you implemented
- Action mapping completeness
- Integration points with MineFlayer (for Agent 2)
- Any testing performed
- Known issues or limitations
```

---

## Coordination Notes

**Agent 1 (Server)** should complete first, as Agents 2 and 3 depend on it for testing.

**Agent 2 (MineFlayer)** and **Agent 3 (Python Bridge)** can work in parallel but need to coordinate on:
- IPC protocol (port 3000, JSON format)
- Action message structure
- State synchronization format

**Integration Test** (After all 3 agents complete):
Once all three agents finish, run this integration test:

```bash
# Terminal 1: Start Minecraft server
cd minecraft-server
bash start-server.sh

# Terminal 2: Start MineFlayer bridge
cd steve1-bot
npm run bridge

# Terminal 3: Run STEVE-1 with multiplayer
cd /home/neo/STEVE-1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1
python steve1/run_agent/run_agent_multiplayer.py --text_prompt "walk forward" --gameplay_length 50
```

Success criteria:
- ✅ Server running
- ✅ Bot spawns on server
- ✅ STEVE-1 actions forwarded to bot
- ✅ Bot executes actions in Minecraft

---

## Progress Tracking

Create a shared progress file that all agents update:

**MULTIPLAYER_PROGRESS.md**:
```markdown
# Multiplayer Implementation Progress

## Agent 1: Minecraft Server
- [ ] Directory created
- [ ] Paper downloaded
- [ ] Server configured
- [ ] Server tested
- [ ] Documentation complete
- Status: [In Progress/Complete/Blocked]
- Issues: [List any blockers]

## Agent 2: MineFlayer Bot
- [ ] Directory created
- [ ] Dependencies installed
- [ ] Bot connection tested
- [ ] IPC bridge skeleton created
- [ ] Documentation complete
- Status: [In Progress/Complete/Blocked]
- Issues: [List any blockers]

## Agent 3: Python Bridge
- [ ] Directory created
- [ ] Bridge class implemented
- [ ] Action translator complete
- [ ] Multiplayer runner created
- [ ] Tests written
- Status: [In Progress/Complete/Blocked]
- Issues: [List any blockers]

## Integration Status
- [ ] All 3 components complete
- [ ] Integration test passed
- [ ] Human + AI gameplay verified
```

---

## Tips for Browser Agents

1. **Read the documentation first** - README.md, STATUS.md, and MULTIPLAYER_IMPLEMENTATION_GUIDE.md contain critical context
2. **Check git status** - See what's already been done
3. **Test incrementally** - Don't build everything at once
4. **Document as you go** - Create clear status files
5. **Coordinate on shared interfaces** - Especially Agents 2 and 3 on the IPC protocol
6. **Ask for help if blocked** - Create detailed STATUS_AGENTX.md files with blockers

---

## Expected Timeline

- **Agent 1**: 20-30 minutes
- **Agent 2**: 30-45 minutes (depends on Agent 1)
- **Agent 3**: 45-60 minutes (can work in parallel with Agent 2)
- **Integration**: 15-30 minutes (after all complete)

**Total**: 2-3 hours with 3 agents working in parallel
