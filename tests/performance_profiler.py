#!/usr/bin/env python3
"""
Minecraft Server Performance Profiler
Measures and benchmarks STEVE-1 environment performance
"""

import sys
import os
import time
import json
import psutil
import tracemalloc
from datetime import datetime
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, '/home/neo/STEVE-1')

# Colors
GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[1;33m'
BLUE = '\033[0;34m'
CYAN = '\033[0;36m'
NC = '\033[0m'


class PerformanceMetrics:
    """Store performance metrics"""
    def __init__(self):
        self.reset_times: List[float] = []
        self.step_times: List[float] = []
        self.memory_usage: Dict[str, float] = {}
        self.cpu_usage: List[float] = []
        self.peak_memory_mb: float = 0

    def add_reset_time(self, duration: float):
        self.reset_times.append(duration)

    def add_step_time(self, duration: float):
        self.step_times.append(duration)

    def set_memory_usage(self, label: str, mb: float):
        self.memory_usage[label] = mb

    def add_cpu_sample(self, percent: float):
        self.cpu_usage.append(percent)

    def get_summary(self) -> Dict:
        """Get summary statistics"""
        def stats(data: List[float]) -> Dict:
            if not data:
                return {}
            return {
                'min': min(data),
                'max': max(data),
                'avg': sum(data) / len(data),
                'count': len(data),
                'total': sum(data),
            }

        return {
            'reset_times': stats(self.reset_times),
            'step_times': stats(self.step_times),
            'memory_usage': self.memory_usage,
            'peak_memory_mb': self.peak_memory_mb,
            'cpu_usage': stats(self.cpu_usage),
        }


class PerformanceProfiler:
    """Profile performance of Minecraft/MineRL"""

    def __init__(self):
        self.metrics = PerformanceMetrics()
        self.start_time = datetime.now()

    def print_header(self):
        print(f"""
{CYAN}╔{'═'*58}╗{NC}
{CYAN}║{' '*13}MINECRAFT SERVER PERFORMANCE PROFILER{' '*6}║{NC}
{CYAN}║{' '*15}STEVE-1 Benchmark & Analysis{' '*16}║{NC}
{CYAN}╚{'═'*58}╝{NC}
""")

    def profile_environment_reset(self, num_resets: int = 5) -> bool:
        """Profile environment reset performance"""
        print(f"\n{BLUE}─ Reset Performance Profile ({num_resets} resets){NC}")

        try:
            import gym

            for i in range(num_resets):
                print(f"  Reset {i+1}/{num_resets}...", end='', flush=True)

                env = gym.make('MineRLObtainDiamond-v0')

                # Memory before reset
                process = psutil.Process(os.getpid())
                mem_before = process.memory_info().rss / (1024 * 1024)

                # Time reset
                reset_start = time.time()
                obs = env.reset()
                reset_time = time.time() - reset_start
                self.metrics.add_reset_time(reset_time)

                # Memory after reset
                mem_after = process.memory_info().rss / (1024 * 1024)
                self.metrics.set_memory_usage(f'after_reset_{i}', mem_after)
                self.metrics.peak_memory_mb = max(self.metrics.peak_memory_mb, mem_after)

                env.close()

                print(f" {reset_time*1000:.1f}ms ({mem_after:.1f}MB)")

            # Summary
            reset_stats = self.metrics.get_summary()['reset_times']
            if reset_stats:
                print(f"\n  {CYAN}Reset Time Summary:{NC}")
                print(f"    Min:   {reset_stats['min']*1000:.1f}ms")
                print(f"    Max:   {reset_stats['max']*1000:.1f}ms")
                print(f"    Avg:   {reset_stats['avg']*1000:.1f}ms")

            return True

        except Exception as e:
            print(f"\n  {RED}Error: {str(e)[:80]}{NC}")
            return False

    def profile_step_performance(self, num_steps: int = 50) -> bool:
        """Profile step execution performance"""
        print(f"\n{BLUE}─ Step Performance Profile ({num_steps} steps){NC}")

        try:
            import gym

            env = gym.make('MineRLObtainDiamond-v0')
            obs = env.reset()

            print(f"  Executing steps...", end='', flush=True)

            process = psutil.Process(os.getpid())

            for step in range(num_steps):
                action = env.action_space.sample()

                # Time step
                step_start = time.time()
                obs, reward, done, info = env.step(action)
                step_time = time.time() - step_start
                self.metrics.add_step_time(step_time)

                # Update memory
                mem_mb = process.memory_info().rss / (1024 * 1024)
                self.metrics.peak_memory_mb = max(self.metrics.peak_memory_mb, mem_mb)

                if step % 10 == 0:
                    print(f" {step+1}", end='', flush=True)

                if done:
                    obs = env.reset()

            env.close()
            print()

            # Summary
            step_stats = self.metrics.get_summary()['step_times']
            if step_stats:
                print(f"\n  {CYAN}Step Time Summary:{NC}")
                print(f"    Min:   {step_stats['min']*1000:.2f}ms")
                print(f"    Max:   {step_stats['max']*1000:.2f}ms")
                print(f"    Avg:   {step_stats['avg']*1000:.2f}ms")
                print(f"    Total: {step_stats['total']:.2f}s")

                fps = step_stats['count'] / step_stats['total']
                print(f"    FPS:   {fps:.1f}")

            return True

        except Exception as e:
            print(f"\n  {RED}Error: {str(e)[:80]}{NC}")
            traceback.print_exc()
            return False

    def profile_memory_usage(self) -> bool:
        """Profile memory usage patterns"""
        print(f"\n{BLUE}─ Memory Usage Profile{NC}")

        try:
            import gym

            process = psutil.Process(os.getpid())

            # Baseline
            baseline_mb = process.memory_info().rss / (1024 * 1024)
            print(f"  Baseline: {baseline_mb:.1f}MB")

            # After environment creation
            env = gym.make('MineRLObtainDiamond-v0')
            created_mb = process.memory_info().rss / (1024 * 1024)
            print(f"  After env creation: {created_mb:.1f}MB (+{created_mb-baseline_mb:.1f}MB)")

            # After reset
            obs = env.reset()
            reset_mb = process.memory_info().rss / (1024 * 1024)
            print(f"  After reset: {reset_mb:.1f}MB (+{reset_mb-created_mb:.1f}MB)")

            # After steps
            for _ in range(10):
                action = env.action_space.sample()
                obs, reward, done, info = env.step(action)

            stepped_mb = process.memory_info().rss / (1024 * 1024)
            print(f"  After 10 steps: {stepped_mb:.1f}MB (+{stepped_mb-reset_mb:.1f}MB)")

            self.metrics.set_memory_usage('baseline', baseline_mb)
            self.metrics.set_memory_usage('after_creation', created_mb)
            self.metrics.set_memory_usage('after_reset', reset_mb)
            self.metrics.set_memory_usage('after_steps', stepped_mb)
            self.metrics.peak_memory_mb = max(stepped_mb, self.metrics.peak_memory_mb)

            env.close()

            # After cleanup
            cleanup_mb = process.memory_info().rss / (1024 * 1024)
            print(f"  After cleanup: {cleanup_mb:.1f}MB (delta: {cleanup_mb-baseline_mb:.1f}MB)")

            return True

        except Exception as e:
            print(f"  {RED}Error: {str(e)[:80]}{NC}")
            return False

    def profile_cpu_usage(self) -> bool:
        """Profile CPU usage during operation"""
        print(f"\n{BLUE}─ CPU Usage Profile{NC}")

        try:
            import gym

            process = psutil.Process(os.getpid())

            # Get baseline
            process.cpu_percent(interval=0.1)  # Warm up

            env = gym.make('MineRLObtainDiamond-v0')
            obs = env.reset()

            print(f"  Monitoring CPU usage (10 steps)...")

            for i in range(10):
                cpu_percent = process.cpu_percent(interval=0.1)
                self.metrics.add_cpu_sample(cpu_percent)

                action = env.action_space.sample()
                obs, reward, done, info = env.step(action)

                print(f"    Step {i+1}: {cpu_percent:.1f}%")

            env.close()

            # Summary
            cpu_stats = self.metrics.get_summary()['cpu_usage']
            if cpu_stats:
                print(f"\n  {CYAN}CPU Usage Summary:{NC}")
                print(f"    Min:  {cpu_stats['min']:.1f}%")
                print(f"    Max:  {cpu_stats['max']:.1f}%")
                print(f"    Avg:  {cpu_stats['avg']:.1f}%")

            return True

        except Exception as e:
            print(f"  {RED}Error: {str(e)[:80]}{NC}")
            return False

    def profile_throughput(self, duration_seconds: float = 30) -> bool:
        """Profile environment throughput (steps per second)"""
        print(f"\n{BLUE}─ Throughput Profile ({duration_seconds}s duration){NC}")

        try:
            import gym

            env = gym.make('MineRLObtainDiamond-v0')
            obs = env.reset()

            start_time = time.time()
            steps_completed = 0
            resets = 0

            print(f"  Measuring throughput...", end='', flush=True)

            while time.time() - start_time < duration_seconds:
                action = env.action_space.sample()
                obs, reward, done, info = env.step(action)
                steps_completed += 1

                if done:
                    obs = env.reset()
                    resets += 1

                if steps_completed % 50 == 0:
                    print(f" {steps_completed}", end='', flush=True)

            elapsed = time.time() - start_time
            env.close()

            throughput = steps_completed / elapsed
            print()
            print(f"\n  {CYAN}Throughput Summary:{NC}")
            print(f"    Steps completed: {steps_completed}")
            print(f"    Duration: {elapsed:.1f}s")
            print(f"    Throughput: {throughput:.2f} steps/second")
            print(f"    Episode resets: {resets}")

            return True

        except Exception as e:
            print(f"  {RED}Error: {str(e)[:80]}{NC}")
            return False

    def run_full_profile(self, quick: bool = False) -> bool:
        """Run complete performance profile"""
        self.print_header()

        if quick:
            print(f"{YELLOW}Quick mode: reduced test iterations{NC}")
            self.profile_memory_usage()
        else:
            print(f"{CYAN}Full profile: this will take several minutes...{NC}\n")
            self.profile_environment_reset(num_resets=3)
            self.profile_memory_usage()
            self.profile_step_performance(num_steps=30)
            self.profile_throughput(duration_seconds=20)

        self.print_summary()
        return True

    def print_summary(self):
        """Print overall summary"""
        summary = self.metrics.get_summary()

        print(f"""
{CYAN}{'='*60}{NC}
{CYAN}PERFORMANCE SUMMARY{NC}
{CYAN}{'='*60}{NC}

{CYAN}Memory Usage:{NC}
  Peak: {self.metrics.peak_memory_mb:.1f}MB
  {json.dumps(self.metrics.memory_usage, indent=4)}

{CYAN}Timing (if available):{NC}
  Reset: {summary.get('reset_times', {})}
  Step:  {summary.get('step_times', {})}

{CYAN}CPU (if profiled):{NC}
  {summary.get('cpu_usage', {})}
""")

    def generate_report(self, filename: str = None) -> str:
        """Generate performance report"""
        if filename is None:
            filename = f"/tmp/performance_profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': self.metrics.get_summary(),
            'system_info': {
                'cpu_count': psutil.cpu_count(),
                'total_memory_gb': psutil.virtual_memory().total / (1024**3),
                'available_memory_gb': psutil.virtual_memory().available / (1024**3),
            },
        }

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"Report saved to: {filename}")
        return filename


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Profile Minecraft server performance for STEVE-1'
    )
    parser.add_argument('--quick', action='store_true',
                       help='Run quick profile (memory only)')
    parser.add_argument('--report', type=str,
                       help='Save report to file')

    args = parser.parse_args()

    profiler = PerformanceProfiler()
    profiler.run_full_profile(quick=args.quick)

    if args.report:
        profiler.generate_report(args.report)
    else:
        profiler.generate_report()


if __name__ == '__main__':
    main()
