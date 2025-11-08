#!/usr/bin/env python3
"""
STEVE-1 Performance Benchmarking

Measure inference speed, GPU utilization, and resource usage.
"""

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class BenchmarkResult:
    """Benchmark measurement result"""
    name: str
    avg_fps: float
    min_fps: float
    max_fps: float
    avg_step_time_ms: float
    total_steps: int
    duration_seconds: float
    gpu_memory_peak_gb: float
    gpu_memory_avg_gb: float


class PerformanceBenchmark:
    """Benchmark STEVE-1 performance"""

    def __init__(self):
        self.logger = logging.getLogger('steve1.benchmark')
        self.has_gpu = torch.cuda.is_available()

    def benchmark_inference(
        self,
        num_steps: int = 1000,
        warmup_steps: int = 50
    ) -> BenchmarkResult:
        """
        Benchmark agent inference performance

        Args:
            num_steps: Number of inference steps
            warmup_steps: Warmup steps before measurement

        Returns:
            BenchmarkResult with performance metrics
        """
        from steve1.config import DEVICE, PRIOR_INFO
        from steve1.data.text_alignment.vae import load_vae_model
        from steve1.utils.embed_utils import get_prior_embed
        from steve1.utils.mineclip_agent_env_utils import (
            load_mineclip_wconfig,
            load_mineclip_agent_env
        )

        self.logger.info("Loading models for benchmark...")

        # Load models
        mineclip = load_mineclip_wconfig()
        prior = load_vae_model(PRIOR_INFO)

        # Generate prompt embedding
        prompt = "walk forward"
        prompt_embed = get_prior_embed(prompt, mineclip, prior, DEVICE)

        # Load agent and environment
        agent, _, env = load_mineclip_agent_env(
            in_model='data/weights/vpt/2x.model',
            in_weights='data/weights/steve1/steve1.weights',
            seed=42,
            cond_scale=6.0
        )

        obs = env.reset()

        self.logger.info(f"Running warmup ({warmup_steps} steps)...")

        # Warmup
        for _ in range(warmup_steps):
            with torch.cuda.amp.autocast():
                action = agent.get_action(obs, prompt_embed)
            obs, _, _, _ = env.step(action)

        # Reset GPU stats
        if self.has_gpu:
            torch.cuda.reset_peak_memory_stats()

        self.logger.info(f"Running benchmark ({num_steps} steps)...")

        # Benchmark loop
        step_times = []
        gpu_memory_samples = []

        start_time = time.time()

        for _ in range(num_steps):
            step_start = time.time()

            # Inference
            with torch.cuda.amp.autocast():
                action = agent.get_action(obs, prompt_embed)

            obs, _, _, _ = env.step(action)

            step_end = time.time()
            step_times.append(step_end - step_start)

            # Sample GPU memory
            if self.has_gpu:
                gpu_memory_samples.append(
                    torch.cuda.memory_allocated(0) / 1024**3
                )

        duration = time.time() - start_time
        env.close()

        # Calculate metrics
        step_times = np.array(step_times)
        fps_values = 1.0 / step_times

        result = BenchmarkResult(
            name="inference_benchmark",
            avg_fps=float(np.mean(fps_values)),
            min_fps=float(np.min(fps_values)),
            max_fps=float(np.max(fps_values)),
            avg_step_time_ms=float(np.mean(step_times) * 1000),
            total_steps=num_steps,
            duration_seconds=duration,
            gpu_memory_peak_gb=(
                torch.cuda.max_memory_allocated(0) / 1024**3
                if self.has_gpu else 0.0
            ),
            gpu_memory_avg_gb=(
                float(np.mean(gpu_memory_samples))
                if gpu_memory_samples else 0.0
            )
        )

        return result

    def benchmark_model_loading(self) -> dict:
        """Benchmark model loading times"""
        self.logger.info("Benchmarking model loading...")

        results = {}

        # MineCLIP loading
        start = time.time()
        from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig
        mineclip = load_mineclip_wconfig()
        results['mineclip_load_time'] = time.time() - start

        # Prior loading
        start = time.time()
        from steve1.config import PRIOR_INFO
        from steve1.data.text_alignment.vae import load_vae_model
        prior = load_vae_model(PRIOR_INFO)
        results['prior_load_time'] = time.time() - start

        # Text encoding
        start = time.time()
        from steve1.config import DEVICE
        from steve1.utils.embed_utils import get_prior_embed
        _ = get_prior_embed("test prompt", mineclip, prior, DEVICE)
        results['text_encoding_time'] = time.time() - start

        # Agent loading
        start = time.time()
        from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env
        agent, _, env = load_mineclip_agent_env(
            in_model='data/weights/vpt/2x.model',
            in_weights='data/weights/steve1/steve1.weights',
            seed=42,
            cond_scale=6.0
        )
        results['agent_load_time'] = time.time() - start

        # Environment reset
        start = time.time()
        env.reset()
        results['env_reset_time'] = time.time() - start

        env.close()

        return results

    def run_comprehensive_benchmark(self) -> dict:
        """Run full benchmark suite"""
        self.logger.info("Starting comprehensive benchmark...")

        results = {
            'timestamp': datetime.now().isoformat(),
            'system': {
                'gpu': torch.cuda.get_device_name(0) if self.has_gpu else 'CPU',
                'cuda_version': torch.version.cuda if self.has_gpu else None,
                'pytorch_version': torch.__version__,
            }
        }

        # Model loading benchmark
        self.logger.info("\n=== Model Loading Benchmark ===")
        loading_results = self.benchmark_model_loading()
        results['loading'] = loading_results

        for name, time_s in loading_results.items():
            self.logger.info(f"{name}: {time_s:.3f}s")

        # Inference benchmark
        self.logger.info("\n=== Inference Benchmark ===")
        inference_result = self.benchmark_inference(
            num_steps=1000,
            warmup_steps=50
        )
        results['inference'] = asdict(inference_result)

        self.logger.info(f"Average FPS: {inference_result.avg_fps:.2f}")
        self.logger.info(f"Average step time: {inference_result.avg_step_time_ms:.2f}ms")
        self.logger.info(f"GPU memory (peak): {inference_result.gpu_memory_peak_gb:.2f}GB")

        return results

    def print_report(self, results: dict):
        """Print formatted benchmark report"""
        print("\n" + "="*60)
        print("STEVE-1 Performance Benchmark Report")
        print("="*60)
        print(f"\nDate: {results['timestamp']}")
        print(f"GPU: {results['system']['gpu']}")
        print(f"PyTorch: {results['system']['pytorch_version']}")

        print("\n" + "-"*60)
        print("Model Loading Performance")
        print("-"*60)

        loading = results['loading']
        print(f"MineCLIP load:    {loading['mineclip_load_time']:.3f}s")
        print(f"Prior load:       {loading['prior_load_time']:.3f}s")
        print(f"Text encoding:    {loading['text_encoding_time']:.3f}s")
        print(f"Agent load:       {loading['agent_load_time']:.3f}s")
        print(f"Environment init: {loading['env_reset_time']:.3f}s")

        total_startup = sum(loading.values())
        print(f"\nTotal startup time: {total_startup:.3f}s")

        print("\n" + "-"*60)
        print("Inference Performance")
        print("-"*60)

        inf = results['inference']
        print(f"Steps measured:   {inf['total_steps']}")
        print(f"Duration:         {inf['duration_seconds']:.1f}s")
        print(f"\nFPS (avg):        {inf['avg_fps']:.2f}")
        print(f"FPS (min):        {inf['min_fps']:.2f}")
        print(f"FPS (max):        {inf['max_fps']:.2f}")
        print(f"\nStep time (avg):  {inf['avg_step_time_ms']:.2f}ms")
        print(f"\nGPU memory (avg): {inf['gpu_memory_avg_gb']:.2f}GB")
        print(f"GPU memory (peak):{inf['gpu_memory_peak_gb']:.2f}GB")

        print("\n" + "="*60 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="STEVE-1 Performance Benchmark")

    parser.add_argument(
        '--output',
        type=str,
        help='Output JSON file for results'
    )

    parser.add_argument(
        '--steps',
        type=int,
        default=1000,
        help='Number of inference steps (default: 1000)'
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    # Run benchmark
    benchmark = PerformanceBenchmark()
    results = benchmark.run_comprehensive_benchmark()

    # Print report
    benchmark.print_report(results)

    # Save to file
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output}")


if __name__ == '__main__':
    main()
