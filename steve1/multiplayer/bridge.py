"""
STEVE-1 Multiplayer Bridge
IPC client for sending actions to MineFlayer bot server.
"""

import socket
import json
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class MinecraftBridge:
    """TCP socket client for communicating with MineFlayer bridge server."""

    def __init__(self, host: str = 'localhost', port: int = 3000, timeout: float = 5.0):
        """
        Initialize MinecraftBridge.

        Args:
            host: Bridge server hostname (default: 'localhost')
            port: Bridge server port (default: 3000)
            timeout: Socket timeout in seconds (default: 5.0)
        """
        self.host = host
        self.port = port
        self.timeout = timeout
        self.socket: Optional[socket.socket] = None
        self.connected = False
        logger.info(f"MinecraftBridge initialized for {host}:{port}")

    def connect(self) -> bool:
        """
        Connect to the bridge server.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            self.socket.connect((self.host, self.port))
            self.connected = True
            logger.info(f"✅ Connected to bridge at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to connect to bridge: {e}")
            self.connected = False
            return False

    def send_action(self, action_dict: Dict[str, Any]) -> bool:
        """
        Send an action to the MineFlayer bot.

        Args:
            action_dict: Action dictionary to send

        Returns:
            True if sent successfully, False otherwise
        """
        if not self.connected or self.socket is None:
            logger.warning("⚠️  Not connected to bridge, attempting reconnect...")
            if not self.connect():
                return False

        try:
            message = json.dumps(action_dict) + '\n'
            self.socket.sendall(message.encode('utf-8'))
            logger.debug(f"📤 Sent action: {action_dict}")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to send action: {e}")
            self.connected = False
            return False

    def close(self):
        """Close the bridge connection."""
        if self.socket:
            try:
                self.socket.close()
                logger.info("🔌 Bridge connection closed")
            except Exception as e:
                logger.error(f"Error closing socket: {e}")
            finally:
                self.connected = False
                self.socket = None

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
