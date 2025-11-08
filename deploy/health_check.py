#!/usr/bin/env python3
"""
STEVE-1 Health Check System

Validates environment, models, and system readiness before deployment.
"""

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch


@dataclass
class HealthCheckResult:
    """Result of a health check"""
    name: str
    passed: bool
    message: str
    critical: bool = False


class HealthChecker:
    """Perform comprehensive health checks"""

    def __init__(self):
        self.logger = logging.getLogger('steve1.health')
        self.results: List[HealthCheckResult] = []

    def check_python_version(self) -> HealthCheckResult:
        """Check Python version compatibility"""
        version = sys.version_info
        passed = version.major == 3 and version.minor >= 10

        return HealthCheckResult(
            name="Python Version",
            passed=passed,
            message=f"Python {version.major}.{version.minor}.{version.micro} "
                    f"({'✓ OK' if passed else '✗ FAIL - requires 3.10+'})",
            critical=True
        )

    def check_cuda_available(self) -> HealthCheckResult:
        """Check CUDA availability"""
        available = torch.cuda.is_available()

        message = "CUDA available ✓" if available else "CUDA not available (CPU mode)"

        return HealthCheckResult(
            name="CUDA",
            passed=available,
            message=message,
            critical=False  # Can run on CPU
        )

    def check_gpu_memory(self) -> HealthCheckResult:
        """Check GPU memory"""
        if not torch.cuda.is_available():
            return HealthCheckResult(
                name="GPU Memory",
                passed=False,
                message="No GPU available",
                critical=False
            )

        try:
            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / 1024**3
            gpu_name = torch.cuda.get_device_name(0)

            # Minimum 8GB recommended
            passed = total_gb >= 8

            return HealthCheckResult(
                name="GPU Memory",
                passed=passed,
                message=f"{gpu_name}: {total_gb:.1f} GB "
                        f"({'✓ OK' if passed else '⚠ Warning - 8GB+ recommended'})",
                critical=False
            )
        except Exception as e:
            return HealthCheckResult(
                name="GPU Memory",
                passed=False,
                message=f"Error checking GPU: {e}",
                critical=False
            )

    def check_java_installation(self) -> HealthCheckResult:
        """Check Java 8 JDK installation"""
        java_home = os.environ.get('JAVA_HOME')

        if not java_home:
            return HealthCheckResult(
                name="Java 8 JDK",
                passed=False,
                message="JAVA_HOME not set",
                critical=True
            )

        java_bin = Path(java_home) / 'bin' / 'java'

        if not java_bin.exists():
            return HealthCheckResult(
                name="Java 8 JDK",
                passed=False,
                message=f"Java not found at {java_bin}",
                critical=True
            )

        # Check version
        try:
            import subprocess
            result = subprocess.run(
                [str(java_bin), '-version'],
                capture_output=True,
                text=True,
                timeout=5
            )

            version_output = result.stderr.lower()
            is_java8 = '1.8' in version_output

            return HealthCheckResult(
                name="Java 8 JDK",
                passed=is_java8,
                message=f"Java found at {java_home} "
                        f"({'✓ Java 8' if is_java8 else '⚠ Not Java 8'})",
                critical=not is_java8
            )
        except Exception as e:
            return HealthCheckResult(
                name="Java 8 JDK",
                passed=False,
                message=f"Error checking Java version: {e}",
                critical=True
            )

    def check_model_weights(self) -> HealthCheckResult:
        """Check all required model weights are present"""
        required_files = {
            'VPT Model': 'data/weights/vpt/2x.model',
            'VPT Weights': 'data/weights/vpt/rl-from-foundation-2x.weights',
            'STEVE-1 Weights': 'data/weights/steve1/steve1.weights',
            'STEVE-1 Prior': 'data/weights/steve1/steve1_prior.pt',
            'MineCLIP Weights': 'data/weights/mineclip/attn.pth',
        }

        missing = []
        found = []

        for name, path in required_files.items():
            if Path(path).exists():
                size_mb = Path(path).stat().st_size / 1024**2
                found.append(f"{name} ({size_mb:.0f}MB)")
            else:
                missing.append(name)

        passed = len(missing) == 0

        if passed:
            message = f"All weights present ✓\n    " + "\n    ".join(found)
        else:
            message = f"Missing weights ✗\n    " + "\n    ".join(missing)

        return HealthCheckResult(
            name="Model Weights",
            passed=passed,
            message=message,
            critical=True
        )

    def check_pytorch_version(self) -> HealthCheckResult:
        """Check PyTorch version"""
        version = torch.__version__

        # Require at least 2.0
        major = int(version.split('.')[0])
        passed = major >= 2

        return HealthCheckResult(
            name="PyTorch Version",
            passed=passed,
            message=f"PyTorch {version} {'✓ OK' if passed else '✗ FAIL - requires 2.0+'}",
            critical=True
        )

    def check_disk_space(self) -> HealthCheckResult:
        """Check available disk space"""
        try:
            import shutil
            total, used, free = shutil.disk_usage('.')
            free_gb = free / 1024**3

            # Require at least 10GB free
            passed = free_gb >= 10

            return HealthCheckResult(
                name="Disk Space",
                passed=passed,
                message=f"{free_gb:.1f} GB available "
                        f"({'✓ OK' if passed else '⚠ Warning - low disk space'})",
                critical=False
            )
        except Exception as e:
            return HealthCheckResult(
                name="Disk Space",
                passed=False,
                message=f"Error checking disk space: {e}",
                critical=False
            )

    def check_steve1_module(self) -> HealthCheckResult:
        """Check steve1 module can be imported"""
        try:
            import steve1
            return HealthCheckResult(
                name="STEVE-1 Module",
                passed=True,
                message="steve1 module importable ✓",
                critical=True
            )
        except ImportError as e:
            return HealthCheckResult(
                name="STEVE-1 Module",
                passed=False,
                message=f"Cannot import steve1: {e}",
                critical=True
            )

    def check_mineclip(self) -> HealthCheckResult:
        """Check MineCLIP can be loaded"""
        try:
            from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig

            mineclip = load_mineclip_wconfig()

            return HealthCheckResult(
                name="MineCLIP",
                passed=True,
                message="MineCLIP loads successfully ✓",
                critical=True
            )
        except Exception as e:
            return HealthCheckResult(
                name="MineCLIP",
                passed=False,
                message=f"Cannot load MineCLIP: {e}",
                critical=True
            )

    def run_all_checks(self) -> bool:
        """
        Run all health checks

        Returns:
            True if all critical checks pass
        """
        print("\n" + "="*60)
        print("STEVE-1 Health Check")
        print("="*60 + "\n")

        # Run all checks
        checks = [
            self.check_python_version(),
            self.check_pytorch_version(),
            self.check_cuda_available(),
            self.check_gpu_memory(),
            self.check_java_installation(),
            self.check_model_weights(),
            self.check_disk_space(),
            self.check_steve1_module(),
            self.check_mineclip(),
        ]

        # Print results
        for check in checks:
            self.results.append(check)
            status = "✓" if check.passed else "✗"
            critical = " [CRITICAL]" if check.critical and not check.passed else ""
            print(f"[{status}] {check.name}{critical}")
            for line in check.message.split('\n'):
                print(f"    {line}")
            print()

        # Summary
        passed = sum(1 for c in checks if c.passed)
        failed = len(checks) - passed
        critical_failed = sum(1 for c in checks if not c.passed and c.critical)

        print("="*60)
        print(f"Results: {passed} passed, {failed} failed")

        if critical_failed > 0:
            print(f"\n⚠ {critical_failed} critical check(s) failed!")
            print("System is NOT ready for production deployment")
            print("="*60 + "\n")
            return False
        else:
            print("\n✓ All critical checks passed")
            print("System is ready for production deployment")
            print("="*60 + "\n")
            return True


def main():
    """Main entry point"""
    checker = HealthChecker()
    ready = checker.run_all_checks()

    sys.exit(0 if ready else 1)


if __name__ == '__main__':
    main()
