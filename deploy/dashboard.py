#!/usr/bin/env python3
"""
STEVE-1 Real-Time Dashboard

Terminal-based dashboard for monitoring system resources and agent execution.
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch


def clear_screen():
    """Clear terminal screen"""
    os.system('clear' if os.name != 'nt' else 'cls')


def get_bar(percent: float, width: int = 30) -> str:
    """Generate a progress bar"""
    filled = int(width * percent / 100)
    bar = '█' * filled + '░' * (width - filled)
    return f"[{bar}] {percent:.1f}%"


def get_system_metrics():
    """Collect system metrics"""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory = psutil.virtual_memory()

    metrics = {
        'cpu_percent': cpu_percent,
        'memory_percent': memory.percent,
        'memory_used_gb': memory.used / 1024**3,
        'memory_total_gb': memory.total / 1024**3,
    }

    # GPU metrics
    if torch.cuda.is_available():
        metrics['gpu_name'] = torch.cuda.get_device_name(0)
        metrics['gpu_memory_used_gb'] = torch.cuda.memory_allocated(0) / 1024**3
        metrics['gpu_memory_total_gb'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        metrics['gpu_memory_percent'] = (metrics['gpu_memory_used_gb'] / metrics['gpu_memory_total_gb']) * 100

        # Try to get GPU utilization with pynvml
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            metrics['gpu_util_percent'] = util.gpu
            metrics['gpu_temp'] = temp
        except:
            metrics['gpu_util_percent'] = None
            metrics['gpu_temp'] = None
    else:
        metrics['gpu_name'] = None

    return metrics


def get_agent_status():
    """Load agent status from file"""
    status_file = Path("logs/agent_status.json")

    if not status_file.exists():
        return {}

    try:
        with open(status_file) as f:
            return json.load(f)
    except:
        return {}


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human readable"""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def render_dashboard():
    """Render the dashboard"""
    clear_screen()

    # Header
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print("╔" + "═" * 78 + "╗")
    print("║" + " STEVE-1 Production Dashboard ".center(78) + "║")
    print("║" + now.center(78) + "║")
    print("╚" + "═" * 78 + "╝")
    print()

    # System metrics
    metrics = get_system_metrics()

    print("┌─ System Resources " + "─" * 59 + "┐")
    print("│")

    # CPU
    print(f"│ CPU Usage:    {get_bar(metrics['cpu_percent'])}")

    # Memory
    print(f"│ Memory:       {get_bar(metrics['memory_percent'])} "
          f"{metrics['memory_used_gb']:.1f}/{metrics['memory_total_gb']:.1f} GB")

    # GPU
    if metrics['gpu_name']:
        print("│")
        print(f"│ GPU:          {metrics['gpu_name']}")
        print(f"│ GPU Memory:   {get_bar(metrics['gpu_memory_percent'])} "
              f"{metrics['gpu_memory_used_gb']:.1f}/{metrics['gpu_memory_total_gb']:.1f} GB")

        if metrics['gpu_util_percent'] is not None:
            print(f"│ GPU Usage:    {get_bar(metrics['gpu_util_percent'])}")

        if metrics['gpu_temp'] is not None:
            temp_bar = get_bar(min(metrics['gpu_temp'] / 100 * 100, 100), width=20)
            print(f"│ GPU Temp:     {temp_bar} {metrics['gpu_temp']}°C")
    else:
        print("│")
        print("│ GPU:          Not available (CPU mode)")

    print("│")
    print("└" + "─" * 78 + "┘")
    print()

    # Agent status
    agents = get_agent_status()

    print("┌─ Active Agents " + "─" * 61 + "┐")
    print("│")

    if not agents:
        print("│ No active agents                                                             │")
    else:
        for agent_id, status in agents.items():
            prompt = status['prompt']
            if len(prompt) > 50:
                prompt = prompt[:47] + "..."

            agent_status = status['status'].upper()
            steps = status['steps_completed']

            # Calculate duration
            start_time = status['start_time']
            end_time = status.get('end_time')

            if end_time:
                duration = end_time - start_time
            else:
                duration = time.time() - start_time

            duration_str = format_duration(duration)

            # Status indicator
            if status['status'] == 'running':
                indicator = '🟢'
            elif status['status'] == 'completed':
                indicator = '✅'
            elif status['status'] == 'failed':
                indicator = '❌'
            else:
                indicator = '⚪'

            print(f"│ {indicator} {agent_id:<20} │ {agent_status:<12} │ {steps:>5} steps │ {duration_str:>8} │")
            print(f"│   Prompt: {prompt:<70} │")
            print("│" + " " * 78 + "│")

    print("│")
    print("└" + "─" * 78 + "┘")
    print()

    # Footer
    print("Press Ctrl+C to exit")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="STEVE-1 Real-Time Dashboard")
    parser.add_argument(
        '--interval',
        type=int,
        default=2,
        help='Update interval in seconds (default: 2)'
    )

    args = parser.parse_args()

    print("Starting STEVE-1 dashboard...")
    print("Press Ctrl+C to exit")
    time.sleep(1)

    try:
        while True:
            render_dashboard()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        clear_screen()
        print("\nDashboard stopped")
        sys.exit(0)


if __name__ == '__main__':
    main()
