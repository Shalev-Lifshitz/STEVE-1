#!/usr/bin/env python3
"""
STEVE-1 Process Manager

Manages agent processes with auto-restart, health monitoring, and graceful shutdown.
"""

import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import psutil


@dataclass
class ProcessInfo:
    """Track managed process information"""
    process_id: str
    pid: Optional[int]
    command: str
    start_time: float
    status: str  # starting, running, stopped, failed
    restart_count: int = 0
    last_restart: Optional[float] = None
    health_check_failures: int = 0


class ProcessManager:
    """Manage STEVE-1 agent processes"""

    def __init__(self, state_file: str = "logs/process_state.json"):
        self.state_file = Path(state_file)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        self.processes: Dict[str, ProcessInfo] = {}
        self.running = True

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger('steve1.process_manager')

        # Load existing state
        self._load_state()

        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info(f"Received signal {signum}, shutting down...")
        self.running = False
        self.stop_all()

    def _load_state(self):
        """Load process state from disk"""
        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    data = json.load(f)

                for proc_id, proc_data in data.items():
                    self.processes[proc_id] = ProcessInfo(**proc_data)

                self.logger.info(f"Loaded state for {len(self.processes)} processes")
            except Exception as e:
                self.logger.error(f"Failed to load state: {e}")

    def _save_state(self):
        """Save process state to disk"""
        try:
            with open(self.state_file, 'w') as f:
                json.dump(
                    {k: asdict(v) for k, v in self.processes.items()},
                    f,
                    indent=2
                )
        except Exception as e:
            self.logger.error(f"Failed to save state: {e}")

    def start_process(
        self,
        process_id: str,
        command: str,
        auto_restart: bool = True
    ) -> bool:
        """
        Start a new process

        Args:
            process_id: Unique identifier for process
            command: Command to execute
            auto_restart: Automatically restart on failure

        Returns:
            True if started successfully
        """
        self.logger.info(f"Starting process {process_id}: {command}")

        try:
            # Start process
            proc = subprocess.Popen(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid  # Create new process group
            )

            # Track process
            info = ProcessInfo(
                process_id=process_id,
                pid=proc.pid,
                command=command,
                start_time=time.time(),
                status="running"
            )
            self.processes[process_id] = info
            self._save_state()

            self.logger.info(f"Process {process_id} started with PID {proc.pid}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start process {process_id}: {e}")
            return False

    def stop_process(self, process_id: str, timeout: int = 30) -> bool:
        """
        Stop a running process gracefully

        Args:
            process_id: Process identifier
            timeout: Seconds to wait before force kill

        Returns:
            True if stopped successfully
        """
        if process_id not in self.processes:
            self.logger.warning(f"Process {process_id} not found")
            return False

        info = self.processes[process_id]

        if info.pid is None:
            self.logger.warning(f"Process {process_id} has no PID")
            return False

        try:
            proc = psutil.Process(info.pid)

            # Send SIGTERM for graceful shutdown
            self.logger.info(f"Stopping process {process_id} (PID {info.pid})...")
            proc.terminate()

            # Wait for process to exit
            try:
                proc.wait(timeout=timeout)
                self.logger.info(f"Process {process_id} stopped gracefully")
            except psutil.TimeoutExpired:
                # Force kill if timeout
                self.logger.warning(f"Process {process_id} did not stop, forcing kill...")
                proc.kill()
                proc.wait(timeout=5)
                self.logger.info(f"Process {process_id} killed")

            info.status = "stopped"
            self._save_state()
            return True

        except psutil.NoSuchProcess:
            self.logger.warning(f"Process {process_id} already stopped")
            info.status = "stopped"
            self._save_state()
            return True
        except Exception as e:
            self.logger.error(f"Failed to stop process {process_id}: {e}")
            return False

    def restart_process(self, process_id: str) -> bool:
        """
        Restart a process

        Args:
            process_id: Process identifier

        Returns:
            True if restarted successfully
        """
        if process_id not in self.processes:
            self.logger.warning(f"Process {process_id} not found")
            return False

        info = self.processes[process_id]

        self.logger.info(f"Restarting process {process_id}...")

        # Stop if running
        if info.pid and self.is_running(process_id):
            self.stop_process(process_id)

        # Start again
        success = self.start_process(process_id, info.command)

        if success:
            info.restart_count += 1
            info.last_restart = time.time()
            self._save_state()

        return success

    def is_running(self, process_id: str) -> bool:
        """
        Check if process is running

        Args:
            process_id: Process identifier

        Returns:
            True if running
        """
        if process_id not in self.processes:
            return False

        info = self.processes[process_id]

        if info.pid is None:
            return False

        try:
            proc = psutil.Process(info.pid)
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def check_health(self, process_id: str) -> bool:
        """
        Perform health check on process

        Args:
            process_id: Process identifier

        Returns:
            True if healthy
        """
        if not self.is_running(process_id):
            return False

        info = self.processes[process_id]

        try:
            proc = psutil.Process(info.pid)

            # Check CPU usage (warn if 0% for extended period)
            cpu_percent = proc.cpu_percent(interval=1.0)

            # Check memory usage
            memory_info = proc.memory_info()
            memory_mb = memory_info.rss / 1024**2

            self.logger.debug(
                f"Process {process_id}: CPU={cpu_percent:.1f}%, Memory={memory_mb:.0f}MB"
            )

            # Basic health check - process is running
            return True

        except Exception as e:
            self.logger.error(f"Health check failed for {process_id}: {e}")
            return False

    def monitor_processes(self, interval: int = 10):
        """
        Monitor all processes and auto-restart if needed

        Args:
            interval: Check interval in seconds
        """
        self.logger.info("Starting process monitor...")

        while self.running:
            for process_id, info in list(self.processes.items()):
                # Skip stopped processes
                if info.status == "stopped":
                    continue

                # Check if running
                if not self.is_running(process_id):
                    self.logger.warning(f"Process {process_id} is not running")

                    # Auto-restart
                    self.logger.info(f"Auto-restarting {process_id}...")
                    self.restart_process(process_id)

                # Health check
                elif not self.check_health(process_id):
                    info.health_check_failures += 1
                    self.logger.warning(
                        f"Health check failed for {process_id} "
                        f"({info.health_check_failures} failures)"
                    )

                    # Restart after 3 consecutive failures
                    if info.health_check_failures >= 3:
                        self.logger.error(f"Process {process_id} unhealthy, restarting...")
                        self.restart_process(process_id)
                        info.health_check_failures = 0
                else:
                    # Reset failure count on successful check
                    info.health_check_failures = 0

            self._save_state()
            time.sleep(interval)

    def stop_all(self):
        """Stop all managed processes"""
        self.logger.info("Stopping all processes...")

        for process_id in list(self.processes.keys()):
            if self.is_running(process_id):
                self.stop_process(process_id)

        self.logger.info("All processes stopped")

    def list_processes(self):
        """Print status of all processes"""
        print("\n" + "="*70)
        print("STEVE-1 Managed Processes")
        print("="*70)

        if not self.processes:
            print("No managed processes")
        else:
            for process_id, info in self.processes.items():
                running = self.is_running(process_id)
                status = "RUNNING" if running else "STOPPED"

                print(f"\nProcess: {process_id}")
                print(f"  Status: {status}")
                print(f"  PID: {info.pid}")
                print(f"  Command: {info.command}")
                print(f"  Started: {datetime.fromtimestamp(info.start_time).strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"  Restarts: {info.restart_count}")

                if running and info.pid:
                    try:
                        proc = psutil.Process(info.pid)
                        cpu = proc.cpu_percent(interval=0.1)
                        mem = proc.memory_info().rss / 1024**2
                        print(f"  CPU: {cpu:.1f}%")
                        print(f"  Memory: {mem:.0f} MB")
                    except:
                        pass

        print("="*70 + "\n")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="STEVE-1 Process Manager")

    parser.add_argument(
        'action',
        choices=['start', 'stop', 'restart', 'list', 'monitor'],
        help='Action to perform'
    )

    parser.add_argument(
        '--id',
        type=str,
        help='Process ID'
    )

    parser.add_argument(
        '--command',
        type=str,
        help='Command to execute (for start action)'
    )

    parser.add_argument(
        '--interval',
        type=int,
        default=10,
        help='Monitor interval in seconds'
    )

    args = parser.parse_args()

    manager = ProcessManager()

    if args.action == 'start':
        if not args.id or not args.command:
            parser.error("start requires --id and --command")
        manager.start_process(args.id, args.command)

    elif args.action == 'stop':
        if not args.id:
            parser.error("stop requires --id")
        manager.stop_process(args.id)

    elif args.action == 'restart':
        if not args.id:
            parser.error("restart requires --id")
        manager.restart_process(args.id)

    elif args.action == 'list':
        manager.list_processes()

    elif args.action == 'monitor':
        manager.monitor_processes(interval=args.interval)


if __name__ == '__main__':
    main()
