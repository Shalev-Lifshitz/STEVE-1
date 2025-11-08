/**
 * STEVE-1 MineFlayer Bot - Basic Connection Test
 *
 * This script creates a simple bot that connects to a Minecraft server
 * and responds to basic chat messages. Use this to verify server connectivity
 * before implementing the full IPC bridge.
 */

const mineflayer = require('mineflayer');

// Configuration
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
  auth: 'offline'  // For local testing without Microsoft account
});

// Event: Bot successfully spawned in world
bot.on('spawn', () => {
  console.log('✅ Bot successfully spawned in world!');
  console.log(`Position: ${bot.entity.position}`);
  console.log(`Health: ${bot.health}/20`);
  console.log(`Gamemode: ${bot.game.gameMode}`);

  // Send greeting message after a short delay
  setTimeout(() => {
    bot.chat('Hello! I am STEVE-1 AI. Ready to learn from humans!');
  }, 1000);
});

// Event: Chat message received
bot.on('chat', (username, message) => {
  // Ignore own messages
  if (username === bot.username) return;

  console.log(`<${username}> ${message}`);

  // Respond to greetings
  if (message.toLowerCase().includes('hello steve')) {
    bot.chat(`Hello ${username}! I'm learning to build in Minecraft!`);
  }

  // Respond to status requests
  if (message.toLowerCase().includes('status')) {
    const pos = bot.entity.position;
    bot.chat(`Position: ${pos.x.toFixed(1)}, ${pos.y.toFixed(1)}, ${pos.z.toFixed(1)} | Health: ${bot.health}/20`);
  }

  // Simple movement commands for testing
  if (message.toLowerCase().includes('jump')) {
    bot.setControlState('jump', true);
    setTimeout(() => bot.setControlState('jump', false), 100);
    bot.chat('Jumping!');
  }
});

// Event: Bot error
bot.on('error', (err) => {
  console.error('❌ Bot error:', err.message);
});

// Event: Bot kicked from server
bot.on('kicked', (reason) => {
  console.error('❌ Bot was kicked:', reason);
});

// Event: Bot disconnected
bot.on('end', () => {
  console.log('🔌 Bot disconnected from server');
});

// Handle Ctrl+C gracefully
process.on('SIGINT', () => {
  console.log('\n🛑 Shutting down bot...');
  bot.quit();
  process.exit(0);
});

console.log('ℹ️  Bot initialized. Waiting for connection...');
