#!/usr/bin/env python3
"""
STEVE-1 Production Monitoring System

Real-time monitoring of agent execution, GPU usage, FPS, and system health.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import psutil
import torch


@dataclass
class SystemMetrics:
    """System resource metrics"""
    timestamp: float
    cpu_percent: float
    memory_used_gb: float
    memory_total_gb: float
    gpu_memory_used_gb: float
    gpu_memory_total_gb: float
    gpu_utilization: float
    gpu_temperature: Optional[float]


@dataclass
class AgentMetrics:
    """Per-agent performance metrics"""
    agent_id: str
    prompt: str
    steps_completed: int
    fps: float
    avg_step_time_ms: float
    status: str


class ProductionMonitor:
    """Monitor STEVE-1 agent execution in production"""

    def __init__(self, metrics_dir: str = "logs/metrics"):
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger('steve1.monitor')
        self.logger.setLevel(logging.INFO)

        # Initialize GPU monitoring
        self.has_gpu = torch.cuda.is_available()
        if self.has_gpu:
            self.gpu_id = 0
            try:
                import pynvml
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_id)
                self.has_nvml = True
            except:
                self.has_nvml = False
                self.logger.warning("pynvml not available, GPU metrics limited")
        else:
            self.has_nvml = False

    def collect_system_metrics(self) -> SystemMetrics:
        """Collect current system resource metrics"""
        # CPU and RAM
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()

        # GPU metrics
        gpu_memory_used = 0
        gpu_memory_total = 0
        gpu_util = 0
        gpu_temp = None

        if self.has_gpu:
            gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
            gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3

            if self.has_nvml:
                try:
                    import pynvml
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
                    util_info = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                    temp_info = pynvml.nvmlDeviceGetTemperature(
                        self.handle,
                        pynvml.NVML_TEMPERATURE_GPU
                    )

                    gpu_memory_used = mem_info.used / 1024**3
                    gpu_memory_total = mem_info.total / 1024**3
                    gpu_util = util_info.gpu
                    gpu_temp = temp_info
                except:
                    pass

        return SystemMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_used_gb=memory.used / 1024**3,
            memory_total_gb=memory.total / 1024**3,
            gpu_memory_used_gb=gpu_memory_used,
            gpu_memory_total_gb=gpu_memory_total,
            gpu_utilization=gpu_util,
            gpu_temperature=gpu_temp
        )

    def log_system_metrics(self, metrics: SystemMetrics):
        """Log system metrics to file"""
        log_file = self.metrics_dir / f"system_{datetime.now().strftime('%Y%m%d')}.jsonl"

        with open(log_file, 'a') as f:
            f.write(json.dumps({
                'timestamp': metrics.timestamp,
                'cpu_percent': metrics.cpu_percent,
                'memory_used_gb': round(metrics.memory_used_gb, 2),
                'memory_total_gb': round(metrics.memory_total_gb, 2),
                'gpu_memory_used_gb': round(metrics.gpu_memory_used_gb, 2),
                'gpu_memory_total_gb': round(metrics.gpu_memory_total_gb, 2),
                'gpu_utilization': metrics.gpu_utilization,
                'gpu_temperature': metrics.gpu_temperature
            }) + '\n')

    def print_system_status(self, metrics: SystemMetrics):
        """Print formatted system status"""
        print("\n" + "="*60)
        print("STEVE-1 System Status")
        print("="*60)
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\nCPU: {metrics.cpu_percent:.1f}%")
        print(f"RAM: {metrics.memory_used_gb:.1f}/{metrics.memory_total_gb:.1f} GB "
              f"({metrics.memory_used_gb/metrics.memory_total_gb*100:.1f}%)")

        if self.has_gpu:
            print(f"\nGPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {metrics.gpu_memory_used_gb:.1f}/{metrics.gpu_memory_total_gb:.1f} GB "
                  f"({metrics.gpu_memory_used_gb/metrics.gpu_memory_total_gb*100:.1f}%)")

            if metrics.gpu_utilization > 0:
                print(f"GPU Utilization: {metrics.gpu_utilization}%")

            if metrics.gpu_temperature:
                print(f"GPU Temperature: {metrics.gpu_temperature}°C")

        print("="*60 + "\n")

    def monitor_agent_status(self):
        """Monitor agent execution from status file"""
        status_file = Path("logs/agent_status.json")

        if not status_file.exists():
            return {}

        try:
            with open(status_file) as f:
                return json.load(f)
        except:
            return {}

    def print_agent_status(self, agents: Dict):
        """Print current agent status"""
        if not agents:
            print("No active agents")
            return

        print("\n" + "="*60)
        print("Active Agents")
        print("="*60)

        for agent_id, status in agents.items():
            print(f"\n{agent_id}:")
            print(f"  Prompt: {status['prompt']}")
            print(f"  Status: {status['status']}")
            print(f"  Steps: {status['steps_completed']}")

            if status['end_time']:
                duration = status['end_time'] - status['start_time']
                print(f"  Duration: {duration:.1f}s")

        print("="*60 + "\n")

    def watch(self, interval_seconds: int = 5):
        """
        Continuously monitor system and agents

        Args:
            interval_seconds: Update interval
        """
        self.logger.info(f"Starting monitoring (update every {interval_seconds}s)")
        self.logger.info("Press Ctrl+C to stop")

        try:
            while True:
                # Collect and display metrics
                metrics = self.collect_system_metrics()
                self.log_system_metrics(metrics)
                self.print_system_status(metrics)

                # Display agent status
                agents = self.monitor_agent_status()
                self.print_agent_status(agents)

                # Wait
                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            self.logger.info("\nMonitoring stopped")

    def generate_report(self, date: Optional[str] = None):
        """
        Generate performance report for a specific date

        Args:
            date: Date in YYYYMMDD format (defaults to today)
        """
        if date is None:
            date = datetime.now().strftime('%Y%m%d')

        log_file = self.metrics_dir / f"system_{date}.jsonl"

        if not log_file.exists():
            print(f"No metrics found for {date}")
            return

        # Load metrics
        metrics = []
        with open(log_file) as f:
            for line in f:
                metrics.append(json.loads(line))

        if not metrics:
            print("No metrics data")
            return

        # Calculate statistics
        cpu_values = [m['cpu_percent'] for m in metrics]
        gpu_mem_values = [m['gpu_memory_used_gb'] for m in metrics]
        gpu_util_values = [m['gpu_utilization'] for m in metrics if m['gpu_utilization'] > 0]

        print("\n" + "="*60)
        print(f"Performance Report - {date}")
        print("="*60)
        print(f"\nTotal measurements: {len(metrics)}")
        print(f"Time range: {datetime.fromtimestamp(metrics[0]['timestamp']).strftime('%H:%M:%S')} - "
              f"{datetime.fromtimestamp(metrics[-1]['timestamp']).strftime('%H:%M:%S')}")

        print(f"\nCPU Usage:")
        print(f"  Average: {sum(cpu_values)/len(cpu_values):.1f}%")
        print(f"  Max: {max(cpu_values):.1f}%")
        print(f"  Min: {min(cpu_values):.1f}%")

        print(f"\nGPU Memory:")
        print(f"  Average: {sum(gpu_mem_values)/len(gpu_mem_values):.1f} GB")
        print(f"  Max: {max(gpu_mem_values):.1f} GB")
        print(f"  Min: {min(gpu_mem_values):.1f} GB")

        if gpu_util_values:
            print(f"\nGPU Utilization:")
            print(f"  Average: {sum(gpu_util_values)/len(gpu_util_values):.1f}%")
            print(f"  Max: {max(gpu_util_values):.1f}%")

        print("="*60 + "\n")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="STEVE-1 Production Monitor")
    parser.add_argument(
        '--watch',
        action='store_true',
        help='Continuously monitor system'
    )
    parser.add_argument(
        '--interval',
        type=int,
        default=5,
        help='Update interval in seconds (default: 5)'
    )
    parser.add_argument(
        '--report',
        type=str,
        metavar='DATE',
        help='Generate report for date (YYYYMMDD)'
    )

    args = parser.parse_args()

    monitor = ProductionMonitor()

    if args.watch:
        monitor.watch(interval_seconds=args.interval)
    elif args.report:
        monitor.generate_report(date=args.report)
    else:
        # One-time status check
        metrics = monitor.collect_system_metrics()
        monitor.print_system_status(metrics)

        agents = monitor.monitor_agent_status()
        monitor.print_agent_status(agents)


if __name__ == '__main__':
    main()
