# STEVE-1 Multiplayer Voice Chat

An AI-powered Minecraft companion that can play alongside humans with voice communication.

## Features

- ✅ **Stable STEVE-1 Agent**: Working text-conditioned gameplay with VPT + MineCLIP
- ✅ **Building Capabilities**: AI can execute complex building tasks
- 🚧 **Multiplayer Mode**: Human + AI playing together (in progress)
- 🚧 **Voice Commands**: Speech-to-text for natural language commands (planned)
- 🚧 **AI Voice Responses**: Text-to-speech for AI communication (planned)
- 🚧 **Conversational AI**: LLM-powered natural conversation (planned)

## Quick Start

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended)
- Conda or virtual environment
- Minecraft 1.18.2

### Installation

```bash
# Clone repository
git clone <repo-url>
cd STEVE-1

# Create conda environment
conda create -n steve1 python=3.10
conda activate steve1

# Install dependencies
pip install -r requirements.txt

# Download model weights
# See: data/weights/README.md for download instructions
```

### Running the AI Agent

```bash
# Basic gameplay test
python steve1/run_agent/run_agent.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --custom_text_prompt "walk forward" \
  --gameplay_length 100 \
  --save_dirpath data/generated_videos/test

# Building demo
python steve1/run_agent/run_agent.py \
  --custom_text_prompt "build a small house" \
  --gameplay_length 200
```

## Architecture

### Current System (Phase 1)
```
STEVE-1 Agent (VPT + MineCLIP)
         ↓
MineDojo Environment
         ↓
Minecraft Simulation
```

### Target System (All Phases)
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
│  └────┬───────────────────┘      │
│       │                          │
│  ┌────▼────────────┐             │
│  │  STEVE-1 Agent  │             │
│  └─────────────────┘             │
└──────────────────────────────────┘
         │
    ┌────▼────────┐
    │  Minecraft  │
    │   Server    │
    │  (Multiplayer)│
    └─────────────┘
         │
    ┌────▼────────┐
    │   Human     │
    │   Player    │
    └─────────────┘
```

## Development Roadmap

See [MULTIPLAYER_VOICE_ROADMAP.md](MULTIPLAYER_VOICE_ROADMAP.md) for detailed plan.

### Phase 1: Multiplayer Foundation (IN PROGRESS)
- [x] STEVE-1 agent stable and operational
- [ ] Minecraft server setup
- [ ] Bot connection to server
- [ ] Human + AI gameplay

### Phase 2: Voice Input
- [ ] Whisper integration
- [ ] Real-time transcription
- [ ] Command parsing

### Phase 3: Voice Output
- [ ] TTS engine setup
- [ ] Natural voice responses

### Phase 4: Conversational AI
- [ ] LLM integration
- [ ] Context management
- [ ] Natural conversation

### Phase 5: Full Integration
- [ ] Voice → Actions
- [ ] Collaborative building
- [ ] Team coordination

## Current Status

### Successfully Completed Tests

1. **10-step basic test**: 0.28 blocks traveled ✅
2. **100-step stability test**: 15.7 blocks traveled ✅
3. **Place dirt blocks (100 steps)**: 6.62 blocks ✅
4. **Build a wall (150 steps)**: 7.13 blocks ✅
5. **Build a small house (200 steps)**: 10.13 blocks ✅

All tests completed with exit code 0. Videos generated successfully.

### Bug Fixes Applied

1. **Observation Format**: Fixed HWC/CHW tensor mismatch in VPT
2. **MineCLIP Imports**: Fixed x-transformers import error
3. **MineDojo Wrapper**: Added inventory and location_stats conversion

## Files Modified

- `steve1/MineRLConditionalAgent.py` - Fixed observation preprocessing
- `MineCLIP/mineclip/mineclip/transformer.py` - Fixed imports
- `steve1/utils/minedojo_wrapper.py` - Enhanced observation format

## Contributing

This project is being developed collaboratively with AI agents. Feel free to:
- Submit issues for bugs or feature requests
- Create pull requests with improvements
- Share ideas for voice chat features
- Test multiplayer functionality

## License

[Add license information]

## Acknowledgments

- STEVE-1: [Original paper](https://arxiv.org/abs/2306.00937)
- MineDojo: [Project page](https://minedojo.org/)
- VPT: [Video PreTraining](https://openai.com/blog/vpt/)
- MineCLIP: [Vision-Language Models for Minecraft]

## Contact

[Add contact information]
