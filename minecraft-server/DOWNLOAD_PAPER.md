# Paper Server Download Instructions

**Status**: Manual download required (network restrictions prevent automatic download)

## Download Paper 1.18.2 Build 388

### Option 1: Direct Download
```bash
wget https://api.papermc.io/v2/projects/paper/versions/1.18.2/builds/388/downloads/paper-1.18.2-388.jar
```

### Option 2: From Web Browser
1. Visit: https://papermc.io/downloads
2. Select version: 1.18.2
3. Download build: 388
4. Expected filename: `paper-1.18.2-388.jar`
5. Expected size: ~40MB

### Option 3: Alternative URL
```bash
curl -L -o paper-1.18.2-388.jar https://papermc.io/api/v2/projects/paper/versions/1.18.2/builds/388/downloads/paper-1.18.2-388.jar
```

## After Download

1. Place the JAR file in this directory: `/home/user/STEVE-1/minecraft-server/`
2. Verify the file size: `ls -lh paper-1.18.2-388.jar` (should be ~40MB)
3. Run the server: `bash start-server.sh`

## Verification

```bash
# Check file exists and has correct size
cd /home/user/STEVE-1/minecraft-server
ls -lh paper-1.18.2-388.jar

# Expected output:
# -rw-r--r-- 1 user user ~40M Nov 8 XX:XX paper-1.18.2-388.jar
```

## Why Paper Instead of Vanilla?

Paper is a high-performance fork of Spigot that offers:
- Better performance than vanilla Minecraft
- More configuration options
- Plugin support (future use)
- Active development and support
- Full compatibility with vanilla clients

For STEVE-1 multiplayer testing, Paper provides a more stable and efficient server environment.
