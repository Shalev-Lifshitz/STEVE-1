# STEVE-1 Multiplayer Voice Chat Roadmap

## Phase 1: Multiplayer Foundation ✅ IN PROGRESS
- [x] STEVE-1 agent working with MineDojo
- [ ] Set up Minecraft server (Vanilla or Paper)
- [ ] Connect STEVE-1 as a bot client to server
- [ ] Test human player + AI bot in same world

## Phase 2: Voice Input (Speech-to-Text)
- [ ] Install Whisper (OpenAI's speech recognition)
- [ ] Set up microphone input capture
- [ ] Real-time audio streaming and transcription
- [ ] Command parsing from voice (e.g., "build a house over there")

## Phase 3: Voice Output (Text-to-Speech)
- [ ] Install TTS engine (Coqui TTS / Bark / ElevenLabs)
- [ ] Generate natural AI voice responses
- [ ] Audio playback system
- [ ] Contextual responses (e.g., "I'm building the wall now")

## Phase 4: Conversational AI Layer
- [ ] Integrate LLM for conversation (local Llama or API)
- [ ] Maintain conversation context and memory
- [ ] Understand commands vs. casual chat
- [ ] Generate natural responses about what AI is doing

## Phase 5: Action-Voice Integration
- [ ] Parse voice commands into STEVE-1 actions
- [ ] AI announces what it's doing
- [ ] Collaborative task planning ("Let's build together")
- [ ] Spatial awareness ("I'll build on the left, you take the right")

## Phase 6: Advanced Features
- [ ] Emotion/personality in voice responses
- [ ] Learning from human player
- [ ] Proactive communication (AI asks questions)
- [ ] Team coordination for complex builds

## Architecture Components

### 1. Minecraft Server
```
┌─────────────────┐
│ Minecraft Server│
│   (Paper/Spigot)│
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼──┐  ┌──▼────┐
│Human │  │STEVE-1│
│Player│  │  Bot  │
└──────┘  └───────┘
```

### 2. Voice Communication Pipeline
```
Human → Microphone → Whisper STT → LLM → STEVE-1 Actions
                                    ↓
AI Response ← TTS ← LLM Response ← Action Feedback
```

### 3. System Integration
```
┌──────────────────────────────────┐
│   Voice Chat Orchestrator        │
│  ┌─────────┐  ┌──────────┐      │
│  │ Whisper │  │   TTS    │      │
│  │  (STT)  │  │ (Voice)  │      │
│  └────┬────┘  └────▲─────┘      │
│       │            │             │
│  ┌────▼────────────┴─────┐      │
│  │   LLM Conversation     │      │
│  │   (Context + Memory)   │      │
│  └────┬───────────────────┘      │
│       │                          │
│  ┌────▼────────────┐             │
│  │  STEVE-1 Agent  │             │
│  │  (VPT+MineCLIP) │             │
│  └─────────────────┘             │
└──────────────────────────────────┘
         │
    ┌────▼────────┐
    │  Minecraft  │
    │   Server    │
    └─────────────┘
```

## Tech Stack

### Multiplayer
- **Server**: Paper (Spigot fork with better performance)
- **Bot Connection**: MineFlayer (JavaScript) or custom protocol
- **Alternative**: MineDojo already supports server connections

### Voice Recognition
- **STT**: OpenAI Whisper (local model)
- **Audio**: PyAudio / sounddevice for mic input
- **Streaming**: Real-time audio chunking

### Voice Synthesis
- **TTS Options**:
  - Coqui TTS (open-source, good quality)
  - Bark (very natural, slower)
  - ElevenLabs API (highest quality, requires API key)
  - pyttsx3 (simple, local, lower quality)

### Conversational AI
- **LLM Options**:
  - Local: Llama 3.1, Mistral, Qwen
  - API: OpenAI GPT-4, Claude
  - Context: LangChain for memory management

### Integration
- **Message Bus**: Redis pub/sub or simple queue
- **State Management**: Track what AI is doing
- **Command Parser**: NLP for voice → game actions

## Next Immediate Steps

1. **Test MineDojo server connection** - Can we connect to existing server?
2. **Set up local Minecraft server** - Paper server for testing
3. **Install Whisper** - Get STT working first
4. **Prototype voice → text → action pipeline**
5. **Add basic TTS responses**

## Development Order

**Week 1**: Multiplayer foundation
- Set up server
- Connect STEVE-1 as bot
- Test human + bot gameplay

**Week 2**: Voice input
- Whisper integration
- Real-time transcription
- Basic command parsing

**Week 3**: Voice output + AI
- TTS setup
- LLM integration
- Basic conversation

**Week 4**: Full integration
- Voice ↔ Actions
- Natural conversation
- Collaborative building

## Success Criteria

- ✅ Human and AI play together on same server
- ✅ Human speaks commands, AI executes them
- ✅ AI responds with voice about actions
- ✅ Natural back-and-forth conversation
- ✅ Collaborative building tasks
