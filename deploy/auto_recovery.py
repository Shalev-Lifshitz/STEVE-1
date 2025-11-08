#!/usr/bin/env python3
"""
STEVE-1 Auto-Recovery System

Monitors system health and automatically recovers from common failure scenarios.
"""

import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import psutil
import torch


@dataclass
class RecoveryAction:
    """Recovery action taken"""
    timestamp: float
    issue: str
    action: str
    success: bool
    details: str


class AutoRecovery:
    """Automatic recovery system for STEVE-1"""

    def __init__(self, config_file: str = "deploy/config/production.yaml"):
        self.config_file = config_file
        self.recovery_log = Path("logs/recovery.jsonl")
        self.recovery_log.parent.mkdir(parents=True, exist_ok=True)

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler("logs/auto_recovery.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('steve1.recovery')

        self.running = True
        self.recovery_count = 0

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self.logger.info("Auto-recovery system initialized")

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info("Shutdown signal received")
        self.running = False

    def log_recovery(self, action: RecoveryAction):
        """Log recovery action"""
        with open(self.recovery_log, 'a') as f:
            f.write(json.dumps({
                'timestamp': action.timestamp,
                'datetime': datetime.fromtimestamp(action.timestamp).isoformat(),
                'issue': action.issue,
                'action': action.action,
                'success': action.success,
                'details': action.details
            }) + '\n')

        self.recovery_count += 1

    def check_gpu_health(self) -> Optional[str]:
        """
        Check GPU health

        Returns:
            Error message if unhealthy, None otherwise
        """
        if not torch.cuda.is_available():
            return "GPU not available"

        try:
            # Test GPU memory allocation
            test_tensor = torch.zeros(1, device='cuda')
            del test_tensor
            torch.cuda.empty_cache()
            return None

        except RuntimeError as e:
            return f"GPU error: {e}"

    def recover_gpu_memory(self) -> bool:
        """
        Attempt to recover GPU memory

        Returns:
            True if successful
        """
        self.logger.warning("Attempting GPU memory recovery...")

        try:
            # Clear PyTorch cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            self.logger.info("GPU memory cache cleared")
            return True

        except Exception as e:
            self.logger.error(f"GPU recovery failed: {e}")
            return False

    def check_disk_space(self) -> Optional[str]:
        """
        Check disk space

        Returns:
            Error message if low, None otherwise
        """
        import shutil

        try:
            total, used, free = shutil.disk_usage('.')
            free_gb = free / 1024**3

            # Warn if less than 5GB free
            if free_gb < 5:
                return f"Low disk space: {free_gb:.1f} GB available"

            return None

        except Exception as e:
            return f"Error checking disk space: {e}"

    def cleanup_old_logs(self) -> bool:
        """
        Clean up old log files to free disk space

        Returns:
            True if successful
        """
        self.logger.info("Cleaning up old logs...")

        try:
            logs_dir = Path("logs")
            if not logs_dir.exists():
                return True

            # Delete log files older than 7 days
            cutoff_time = time.time() - (7 * 24 * 3600)
            deleted_count = 0

            for log_file in logs_dir.glob("*.log"):
                if log_file.stat().st_mtime < cutoff_time:
                    log_file.unlink()
                    deleted_count += 1

            self.logger.info(f"Deleted {deleted_count} old log files")
            return True

        except Exception as e:
            self.logger.error(f"Log cleanup failed: {e}")
            return False

    def check_memory_usage(self) -> Optional[str]:
        """
        Check system memory usage

        Returns:
            Error message if high, None otherwise
        """
        memory = psutil.virtual_memory()

        # Warn if over 90%
        if memory.percent > 90:
            return f"High memory usage: {memory.percent:.1f}%"

        return None

    def check_cpu_temperature(self) -> Optional[str]:
        """
        Check CPU temperature

        Returns:
            Warning message if high, None otherwise
        """
        try:
            temps = psutil.sensors_temperatures()

            if 'coretemp' in temps:
                for entry in temps['coretemp']:
                    if entry.current > 85:
                        return f"High CPU temperature: {entry.current}°C"

            return None

        except:
            # Temperature monitoring not available
            return None

    def check_process_health(self) -> Optional[str]:
        """
        Check for zombie processes or high resource usage

        Returns:
            Error message if issues found, None otherwise
        """
        try:
            # Check for zombie processes
            zombie_count = 0
            high_memory_procs = []

            for proc in psutil.process_iter(['pid', 'name', 'status', 'memory_percent']):
                try:
                    if proc.info['status'] == psutil.STATUS_ZOMBIE:
                        zombie_count += 1

                    # Check for processes using >10GB memory
                    if proc.info['memory_percent'] and proc.info['memory_percent'] > 20:
                        high_memory_procs.append(
                            f"{proc.info['name']} (PID {proc.info['pid']})"
                        )

                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            issues = []

            if zombie_count > 0:
                issues.append(f"{zombie_count} zombie processes")

            if high_memory_procs:
                issues.append(f"High memory processes: {', '.join(high_memory_procs[:3])}")

            return "; ".join(issues) if issues else None

        except Exception as e:
            return f"Error checking processes: {e}"

    def monitor_and_recover(self, interval: int = 30):
        """
        Continuously monitor system and perform recovery

        Args:
            interval: Check interval in seconds
        """
        self.logger.info(f"Starting auto-recovery monitor (interval: {interval}s)")

        while self.running:
            try:
                # Check GPU health
                gpu_issue = self.check_gpu_health()
                if gpu_issue:
                    self.logger.warning(f"GPU issue detected: {gpu_issue}")

                    success = self.recover_gpu_memory()

                    action = RecoveryAction(
                        timestamp=time.time(),
                        issue=gpu_issue,
                        action="clear_gpu_cache",
                        success=success,
                        details="Cleared PyTorch GPU cache"
                    )
                    self.log_recovery(action)

                # Check disk space
                disk_issue = self.check_disk_space()
                if disk_issue:
                    self.logger.warning(f"Disk issue detected: {disk_issue}")

                    success = self.cleanup_old_logs()

                    action = RecoveryAction(
                        timestamp=time.time(),
                        issue=disk_issue,
                        action="cleanup_logs",
                        success=success,
                        details="Cleaned up old log files"
                    )
                    self.log_recovery(action)

                # Check memory usage
                memory_issue = self.check_memory_usage()
                if memory_issue:
                    self.logger.warning(f"Memory issue: {memory_issue}")

                # Check CPU temperature
                temp_issue = self.check_cpu_temperature()
                if temp_issue:
                    self.logger.warning(f"Temperature warning: {temp_issue}")

                # Check process health
                proc_issue = self.check_process_health()
                if proc_issue:
                    self.logger.info(f"Process info: {proc_issue}")

                # Log status
                if self.recovery_count > 0 and self.recovery_count % 10 == 0:
                    self.logger.info(f"Auto-recovery stats: {self.recovery_count} actions taken")

            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")

            time.sleep(interval)

        self.logger.info("Auto-recovery monitor stopped")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="STEVE-1 Auto-Recovery System")
    parser.add_argument(
        '--interval',
        type=int,
        default=30,
        help='Check interval in seconds (default: 30)'
    )

    args = parser.parse_args()

    recovery = AutoRecovery()
    recovery.monitor_and_recover(interval=args.interval)


if __name__ == '__main__':
    main()
