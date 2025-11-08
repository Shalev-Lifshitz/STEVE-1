/**
 * STEVE-1 IPC Bridge Server
 *
 * Receives actions from Python (Agent 3) via TCP socket
 * and executes them on the Minecraft bot.
 *
 * Protocol: JSON messages over TCP, newline-delimited
 * Port: 3000
 * Host: localhost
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

// Bot event handlers
bot.on('spawn', () => {
  console.log('✅ Bot connected to Minecraft server');
  console.log(`Position: ${bot.entity.position}`);
  console.log(`Health: ${bot.health}/20`);
  console.log(`Gamemode: ${bot.game.gameMode}`);
  botReady = true;
  bot.chat('IPC Bridge active - awaiting Python commands');
});

bot.on('error', (err) => {
  console.error('❌ Bot error:', err.message);
});

bot.on('kicked', (reason) => {
  console.error('❌ Bot kicked:', reason);
});

bot.on('end', () => {
  console.log('🔌 Bot disconnected from Minecraft server');
});

/**
 * Execute a STEVE-1 action on the Minecraft bot
 * @param {Object} action - Action object from STEVE-1
 */
function executeAction(action) {
  if (!botReady) {
    console.warn('⚠️  Bot not ready, queuing action:', action);
    return { status: 'error', message: 'Bot not ready' };
  }

  console.log('📥 Received action:', JSON.stringify(action));

  try {
    // Movement controls
    if (action.forward !== undefined) {
      bot.setControlState('forward', action.forward);
      if (action.forward && action.duration) {
        setTimeout(() => bot.setControlState('forward', false), action.duration);
      }
    }

    if (action.back !== undefined) {
      bot.setControlState('back', action.back);
      if (action.back && action.duration) {
        setTimeout(() => bot.setControlState('back', false), action.duration);
      }
    }

    if (action.left !== undefined) {
      bot.setControlState('left', action.left);
      if (action.left && action.duration) {
        setTimeout(() => bot.setControlState('left', false), action.duration);
      }
    }

    if (action.right !== undefined) {
      bot.setControlState('right', action.right);
      if (action.right && action.duration) {
        setTimeout(() => bot.setControlState('right', false), action.duration);
      }
    }

    if (action.jump !== undefined) {
      bot.setControlState('jump', action.jump);
      if (action.jump) {
        setTimeout(() => bot.setControlState('jump', false), 100);
      }
    }

    if (action.sprint !== undefined) {
      bot.setControlState('sprint', action.sprint);
    }

    if (action.sneak !== undefined) {
      bot.setControlState('sneak', action.sneak);
    }

    // Camera control (yaw, pitch)
    if (action.camera && Array.isArray(action.camera) && action.camera.length === 2) {
      const [yaw, pitch] = action.camera;
      bot.look(yaw, pitch, true);
    }

    // Use item (right-click)
    if (action.use) {
      bot.activateItem();
    }

    // Attack (left-click)
    if (action.attack) {
      const entity = bot.nearestEntity();
      if (entity && bot.entity.position.distanceTo(entity.position) < 4) {
        bot.attack(entity);
      } else {
        bot.swingArm();
      }
    }

    // Hotbar selection (0-8)
    if (action.hotbar !== undefined) {
      if (action.hotbar >= 0 && action.hotbar <= 8) {
        bot.setQuickBarSlot(action.hotbar);
      }
    }

    // Chat message
    if (action.chat) {
      bot.chat(action.chat);
    }

    return { status: 'ok', action };
  } catch (err) {
    console.error('❌ Error executing action:', err.message);
    return { status: 'error', message: err.message };
  }
}

/**
 * Get current bot state for sending back to Python
 */
function getBotState() {
  if (!botReady) {
    return { ready: false };
  }

  return {
    ready: true,
    position: {
      x: bot.entity.position.x,
      y: bot.entity.position.y,
      z: bot.entity.position.z
    },
    health: bot.health,
    food: bot.food,
    yaw: bot.entity.yaw,
    pitch: bot.entity.pitch,
    gameMode: bot.game.gameMode,
    heldItem: bot.heldItem ? bot.heldItem.name : null
  };
}

// Create TCP server for IPC
const server = net.createServer((socket) => {
  console.log('🔌 Python client connected');

  let buffer = '';

  socket.on('data', (data) => {
    buffer += data.toString();

    // Process newline-delimited JSON messages
    const lines = buffer.split('\n');
    buffer = lines.pop(); // Keep incomplete line in buffer

    lines.forEach(line => {
      if (!line.trim()) return;

      try {
        const message = JSON.parse(line);

        // Handle different message types
        if (message.type === 'action') {
          const result = executeAction(message.data);
          socket.write(JSON.stringify(result) + '\n');
        } else if (message.type === 'get_state') {
          const state = getBotState();
          socket.write(JSON.stringify({ status: 'ok', state }) + '\n');
        } else if (message.type === 'ping') {
          socket.write(JSON.stringify({ status: 'ok', message: 'pong' }) + '\n');
        } else {
          // Legacy: treat as direct action for backwards compatibility
          const result = executeAction(message);
          socket.write(JSON.stringify(result) + '\n');
        }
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

  // Send initial connection acknowledgment
  socket.write(JSON.stringify({ status: 'connected', message: 'IPC Bridge ready' }) + '\n');
});

// Start IPC server
server.listen(IPC_PORT, IPC_HOST, () => {
  console.log(`✅ IPC Bridge listening on ${IPC_HOST}:${IPC_PORT}`);
  console.log('ℹ️  Waiting for Python client connection...');
});

// Handle shutdown
process.on('SIGINT', () => {
  console.log('\n🛑 Shutting down bridge server...');
  bot.quit();
  server.close();
  process.exit(0);
});
