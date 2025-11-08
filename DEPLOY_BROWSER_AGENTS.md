# Deploy 3 Browser Agents for STEVE-1 Multiplayer

## Step 1: Push to GitHub

You need to push the commits to GitHub first. Run this command:

```bash
cd /home/neo/STEVE-1
git push origin main
```

If prompted for credentials, use your GitHub username and a Personal Access Token (not password).

**Or** use GitHub Desktop or VS Code to push the commits.

Once pushed, verify at: https://github.com/Seraphiel102/STEVE-1

---

## Step 2: Deploy 3 Browser Agents

Open 3 browser tabs with Claude Code and paste each agent's prompt from `BROWSER_AGENT_PROMPTS.md`:

### Agent 1: Minecraft Server Setup (Deploy First)
**Repository**: https://github.com/Seraphiel102/STEVE-1
**Files to Read**: README.md, STATUS.md, MULTIPLAYER_IMPLEMENTATION_GUIDE.md

**Tasks**:
1. Download Paper 1.18.2 Minecraft server
2. Configure server (creative mode, offline, peaceful)
3. Create startup script
4. Test server launches successfully
5. Create documentation

**Expected Time**: 20-30 minutes

---

### Agent 2: MineFlayer Bot Client (Deploy After Agent 1)
**Repository**: https://github.com/Seraphiel102/STEVE-1
**Files to Read**: README.md, STATUS.md, MULTIPLAYER_IMPLEMENTATION_GUIDE.md

**Tasks**:
1. Initialize Node.js project
2. Install mineflayer package
3. Create basic bot connection test
4. Create IPC bridge server skeleton
5. Test bot connects to server
6. Document IPC protocol

**Expected Time**: 30-45 minutes

---

### Agent 3: Python Action Bridge (Can Work in Parallel with Agent 2)
**Repository**: https://github.com/Seraphiel102/STEVE-1
**Files to Read**: README.md, STATUS.md, MULTIPLAYER_IMPLEMENTATION_GUIDE.md, steve1/utils/minedojo_wrapper.py

**Tasks**:
1. Create `steve1/multiplayer/bridge.py` with IPC client
2. Create `steve1/multiplayer/action_translator.py` for MineRL → Minecraft mapping
3. Create `steve1/run_agent/run_agent_multiplayer.py`
4. Write unit tests
5. Document action format

**Expected Time**: 45-60 minutes

---

## Step 3: Monitor Progress

Each agent will create a status file when complete:
- `STATUS_AGENT1.md`
- `STATUS_AGENT2.md`
- `STATUS_AGENT3.md`

They'll also update `MULTIPLAYER_PROGRESS.md` with their progress.

---

## Step 4: Integration Test (After All 3 Complete)

Once all agents finish, run this integration test:

```bash
# Terminal 1: Start Minecraft server
cd /home/neo/STEVE-1/minecraft-server
bash start-server.sh

# Terminal 2: Start MineFlayer bridge
cd /home/neo/STEVE-1/steve1-bot
npm run bridge

# Terminal 3: Run STEVE-1 with multiplayer
cd /home/neo/STEVE-1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1
python steve1/run_agent/run_agent_multiplayer.py --text_prompt "walk forward" --gameplay_length 50
```

---

## Success Criteria

✅ Server running on localhost:25565
✅ Bot spawns on server
✅ STEVE-1 actions forwarded through bridge
✅ Bot executes actions in Minecraft
✅ Human player can join and see bot

---

## Timeline

- **Agent 1**: 20-30 min
- **Agent 2**: 30-45 min (waiting for Agent 1)
- **Agent 3**: 45-60 min (parallel with Agent 2)
- **Integration**: 15-30 min

**Total**: 2-3 hours with 3 agents working in parallel

---

## Next: Voice Chat (Phase 2)

After multiplayer foundation works:
1. Integrate Whisper (speech-to-text)
2. Add TTS (text-to-speech)
3. Connect LLM for conversation
4. Build voice → action pipeline

---

**Repository**: https://github.com/Seraphiel102/STEVE-1
**Browser Agent Prompts**: See `BROWSER_AGENT_PROMPTS.md`
