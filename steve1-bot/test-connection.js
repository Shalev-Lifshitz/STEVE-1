/**
 * STEVE-1 Bot Connection Test
 *
 * Quick test to verify the Minecraft server is running
 * and the bot can successfully connect.
 */

const mineflayer = require('mineflayer');

console.log('🧪 Testing Minecraft server connection...');
console.log('Attempting to connect to localhost:25565');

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
  console.log(`Health: ${bot.health}/20`);
  console.log(`Gamemode: ${bot.game.gameMode}`);

  // Disconnect after successful test
  setTimeout(() => {
    console.log('✅ Test passed - disconnecting...');
    bot.quit();
    process.exit(0);
  }, 1000);
});

bot.on('error', (err) => {
  console.error('❌ Connection failed:', err.message);
  console.error('\nPossible issues:');
  console.error('  1. Minecraft server is not running');
  console.error('  2. Server is not on localhost:25565');
  console.error('  3. Server version is not 1.18.2');
  console.error('  4. Server firewall blocking connection');
  process.exit(1);
});

bot.on('kicked', (reason) => {
  console.error('❌ Bot was kicked:', reason);
  process.exit(1);
});

// Timeout after 10 seconds
setTimeout(() => {
  console.error('❌ Connection timeout - server may not be responding');
  process.exit(1);
}, 10000);
