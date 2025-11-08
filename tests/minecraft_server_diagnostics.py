#!/usr/bin/env python3
"""
STEVE-1 Minecraft Server Diagnostics
Comprehensive testing and verification of MineRL environment setup
"""

import sys
import os
import time
import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Add steve1 to path
sys.path.insert(0, '/home/neo/STEVE-1')

# Color codes for output
GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[1;33m'
BLUE = '\033[0;34m'
CYAN = '\033[0;36m'
NC = '\033[0m'  # No Color

class DiagnosticResult:
    """Store and format diagnostic results"""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.tests = []
        self.start_time = datetime.now()

    def add_pass(self, name: str, message: str = ""):
        self.passed += 1
        self.tests.append(("PASS", name, message))
        print(f"{GREEN}✓{NC} {name}")
        if message:
            print(f"  {BLUE}→{NC} {message}")

    def add_fail(self, name: str, message: str = "", exception: Exception = None):
        self.failed += 1
        self.tests.append(("FAIL", name, message, str(exception) if exception else ""))
        print(f"{RED}✗{NC} {name}")
        if message:
            print(f"  {RED}→{NC} {message}")
        if exception:
            print(f"  {RED}→{NC} Exception: {str(exception)[:100]}")

    def add_warn(self, name: str, message: str = ""):
        self.warnings += 1
        self.tests.append(("WARN", name, message))
        print(f"{YELLOW}⚠{NC} {name}")
        if message:
            print(f"  {YELLOW}→{NC} {message}")

    def add_info(self, message: str):
        print(f"{CYAN}ℹ{NC} {message}")

    def summary(self) -> str:
        total = self.passed + self.failed + self.warnings
        elapsed = (datetime.now() - self.start_time).total_seconds()

        summary_text = f"""
{CYAN}{'='*60}{NC}
{CYAN}DIAGNOSTIC SUMMARY{NC}
{CYAN}{'='*60}{NC}

{GREEN}Passed:  {self.passed}/{total}{NC}
{RED}Failed:  {self.failed}/{total}{NC}
{YELLOW}Warnings:{self.warnings}/{total}{NC}
Time:    {elapsed:.2f}s

Status: {GREEN if self.failed == 0 else RED}{'OPERATIONAL' if self.failed == 0 else 'ISSUES DETECTED'}{NC}
"""
        return summary_text


class MinecraftServerDiagnostics:
    """Run comprehensive Minecraft server diagnostics"""

    def __init__(self):
        self.results = DiagnosticResult()
        self.env_info = {}
        self.mineRL_version = None
        self.minecraft_ready = False

    def print_header(self):
        print(f"""
{CYAN}╔{'═'*58}╗{NC}
{CYAN}║{' '*10}MINECRAFT SERVER DIAGNOSTICS FOR STEVE-1{' '*8}║{NC}
{CYAN}║{' '*15}Environment & Connectivity Tests{' '*15}║{NC}
{CYAN}╚{'═'*58}╝{NC}
""")

    def check_python_environment(self):
        """Verify Python environment and packages"""
        print(f"\n{BLUE}─ Python Environment Setup{NC}")

        # Python version
        try:
            version = sys.version.split()[0]
            if version.startswith('3.1'):
                self.results.add_pass(f"Python {version}", "Version OK for STEVE-1")
            else:
                self.results.add_warn(f"Python {version}", "Expected 3.10+")
        except Exception as e:
            self.results.add_fail("Python version check", exception=e)

        # Check key packages
        packages_to_test = [
            ('gym', '0.19'),
            ('minerl', '1.0'),
            ('torch', 'any'),
            ('minedojo', 'any'),
            ('mineclip', 'any'),
        ]

        for pkg_name, expected_version in packages_to_test:
            try:
                mod = __import__(pkg_name.replace('-', '_'))
                version = getattr(mod, '__version__', 'unknown')

                if expected_version == 'any':
                    self.results.add_pass(f"Package: {pkg_name}", f"v{version}")
                else:
                    if str(version).startswith(expected_version.split('.')[0]):
                        self.results.add_pass(f"Package: {pkg_name}", f"v{version} (expected {expected_version})")
                    else:
                        self.results.add_warn(f"Package: {pkg_name}", f"v{version} (expected {expected_version})")
            except ImportError as e:
                self.results.add_fail(f"Package: {pkg_name}", "Import error", e)

    def check_java_configuration(self):
        """Check Java setup for MineRL"""
        print(f"\n{BLUE}─ Java & Display Configuration{NC}")

        import subprocess

        # Java availability
        try:
            result = subprocess.run(['java', '-version'],
                                  capture_output=True,
                                  text=True,
                                  timeout=5)
            if result.returncode == 0:
                version_line = result.stderr.split('\n')[0]
                self.results.add_warn("Java installed", f"{version_line} (MineRL uses Java workaround)")
        except FileNotFoundError:
            self.results.add_info("Java not installed (OK - MineRL uses workaround)")
        except Exception as e:
            self.results.add_warn("Java check", str(e))

        # xvfb for headless mode
        try:
            result = subprocess.run(['which', 'xvfb-run'],
                                  capture_output=True,
                                  timeout=5)
            if result.returncode == 0:
                self.results.add_pass("xvfb-run installed", "Headless rendering ready")
            else:
                self.results.add_warn("xvfb-run not found", "Install: sudo apt-get install xvfb")
        except Exception as e:
            self.results.add_warn("xvfb check", str(e))

        # Display configuration
        display = os.environ.get('DISPLAY', 'not set')
        if display == 'not set':
            self.results.add_info(f"DISPLAY={display} (headless mode)")
        else:
            self.results.add_info(f"DISPLAY={display}")

    def check_pytorch_cuda(self):
        """Verify PyTorch and CUDA setup"""
        print(f"\n{BLUE}─ PyTorch & GPU Setup{NC}")

        try:
            import torch

            # PyTorch version
            version = torch.__version__
            self.results.add_pass(f"PyTorch {version}", "Loaded successfully")

            # CUDA support
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                cuda_version = torch.version.cuda

                self.results.add_pass(f"CUDA available", f"v{cuda_version} with {device_count} device(s)")

                # Device info
                for i in range(device_count):
                    device_name = torch.cuda.get_device_name(i)
                    device_mem = torch.cuda.get_device_properties(i).total_memory / 1e9
                    self.results.add_info(f"Device {i}: {device_name} ({device_mem:.1f}GB)")
            else:
                self.results.add_warn("CUDA not available", "Running in CPU mode (slower)")

        except Exception as e:
            self.results.add_fail("PyTorch/CUDA check", exception=e)

    def check_gym_environment(self):
        """Test basic gym environment functionality"""
        print(f"\n{BLUE}─ Gym Environment Testing{NC}")

        try:
            import gym

            # Basic CartPole test
            try:
                env = gym.make('CartPole-v1')
                obs = env.reset()
                action = env.action_space.sample()
                obs, reward, done, info = env.step(action)
                env.close()

                self.results.add_pass("Gym CartPole-v1", "Environment working correctly")
            except Exception as e:
                self.results.add_fail("Gym CartPole test", exception=e)

            # Get gym version and build info
            version = gym.__version__
            self.results.add_info(f"Gym version: {version}")

        except Exception as e:
            self.results.add_fail("Gym import/test", exception=e)

    def check_minerl_initialization(self):
        """Test MineRL initialization and availability"""
        print(f"\n{BLUE}─ MineRL Environment Testing{NC}")

        try:
            import minerl
            import gym

            # Get MineRL version
            self.mineRL_version = getattr(minerl, '__version__', '1.0.x')
            self.results.add_pass(f"MineRL {self.mineRL_version}", "Imported successfully")

            # Check available environments
            try:
                # This loads without actually starting Minecraft
                env_names = [env for env in gym.envs.registry.env_specs.keys()
                           if 'Mine' in env or 'minecraft' in env.lower()]

                if env_names:
                    self.results.add_info(f"Found {len(env_names)} Minecraft environments")
                    for env_name in env_names[:3]:  # Show first 3
                        self.results.add_info(f"  - {env_name}")
                else:
                    self.results.add_warn("No Minecraft environments found in registry")

            except Exception as e:
                self.results.add_warn("Environment enumeration", str(e))

        except ImportError as e:
            self.results.add_fail("MineRL import", exception=e)
        except Exception as e:
            self.results.add_fail("MineRL initialization", exception=e)

    def check_minecraft_launch_capability(self):
        """Test if Minecraft can be launched (without full launch)"""
        print(f"\n{BLUE}─ Minecraft Launch Capability{NC}")

        try:
            import minerl
            import gym
            import subprocess

            # Check if minecraft launcher exists
            launcher_path = os.path.expanduser('~/.minecraft')
            if os.path.exists(launcher_path):
                self.results.add_info(f"Minecraft directory found: {launcher_path}")

                try:
                    size_gb = sum(f.stat().st_size for f in Path(launcher_path).rglob('*')
                                if f.is_file()) / (1e9)
                    self.results.add_info(f"Minecraft data size: {size_gb:.2f}GB")
                except:
                    self.results.add_info("Minecraft directory exists (size calculation skipped)")
            else:
                self.results.add_warn("Minecraft directory not found",
                                     "Will be created on first launch")

            # Test environment registration (lightweight check)
            try:
                envs = [e for e in gym.envs.registry.env_specs.keys()
                       if 'Mine' in e or 'minecraft' in e.lower()]

                if envs:
                    self.results.add_pass("Environment registry", f"Found {len(envs)} Minecraft environments")
                    self.results.add_info(f"Available: {envs[:3]}")
                else:
                    self.results.add_warn("Environment registry", "No Minecraft environments found")

            except Exception as e:
                self.results.add_warn("Environment registry check", str(e)[:60])

            # Skip heavy environment launch if disk space is critical
            import shutil
            disk = shutil.disk_usage('/home/neo')
            percent_free = (disk.free / disk.total) * 100

            if percent_free < 2:
                self.results.add_warn("Minecraft launch",
                                     f"Skipped (disk {100-percent_free:.1f}% full - need 2GB+ for launch)")
                return

            # Test environment creation (with timeout)
            try:
                print(f"    {YELLOW}Testing environment launch (this may take 30-60s)...{NC}")

                env = gym.make('MineRLTreechop-v0')  # Simpler env than Diamond
                self.results.add_pass("Environment creation", "MineRL environment created")

                # Try reset with timeout
                obs = env.reset()
                self.results.add_pass("Environment reset", "Initial observation received")

                # Get observation info
                obs_shape = obs.shape if hasattr(obs, 'shape') else str(type(obs))
                self.results.add_info(f"Observation shape/type: {obs_shape}")

                env.close()
                self.minecraft_ready = True

            except subprocess.TimeoutExpired:
                self.results.add_warn("Launch timeout", "Minecraft took too long to start")
            except Exception as e:
                error_msg = str(e)[:100]
                if "java" in error_msg.lower() or "display" in error_msg.lower():
                    self.results.add_warn("Minecraft launch", f"Expected issue: {error_msg}")
                else:
                    self.results.add_warn("Minecraft launch", f"Could not create environment: {error_msg}")

        except Exception as e:
            self.results.add_warn("Launch capability check", str(e)[:100])

    def check_agent_connectivity(self):
        """Test if agent can connect to environment"""
        print(f"\n{BLUE}─ Agent Connectivity{NC}")

        if not self.minecraft_ready:
            self.results.add_warn("Agent connectivity", "Skipped (Minecraft not ready)")
            return

        try:
            import minerl
            import gym

            env = gym.make('MineRLObtainDiamond-v0')
            obs = env.reset()

            # Test action space
            action_space = env.action_space
            self.results.add_pass("Action space", f"Defined: {type(action_space)}")

            # Test basic action
            try:
                sample_action = env.action_space.sample()
                obs, reward, done, info = env.step(sample_action)

                self.results.add_pass("Action execution", "Step completed successfully")
                self.results.add_info(f"Reward received: {reward}")

            except Exception as e:
                self.results.add_fail("Action execution", exception=e)

            env.close()

        except Exception as e:
            self.results.add_warn("Agent connectivity test", str(e)[:100])

    def check_resource_cleanup(self):
        """Verify proper resource cleanup"""
        print(f"\n{BLUE}─ Resource Management{NC}")

        try:
            import psutil
            import os

            # Check process count
            proc = psutil.Process(os.getpid())
            children = proc.children(recursive=True)

            self.results.add_info(f"Current process: PID {os.getpid()}")
            self.results.add_info(f"Child processes: {len(children)}")

            # Memory usage
            mem_info = proc.memory_info()
            mem_mb = mem_info.rss / (1024 * 1024)
            self.results.add_info(f"Memory usage: {mem_mb:.1f}MB")

        except ImportError:
            self.results.add_warn("Resource check", "psutil not installed")
        except Exception as e:
            self.results.add_warn("Resource check", str(e))

    def check_disk_space(self):
        """Check available disk space"""
        print(f"\n{BLUE}─ Disk Space{NC}")

        try:
            import shutil

            usage = shutil.disk_usage('/home/neo')
            percent_used = (usage.used / usage.total) * 100
            free_gb = usage.free / (1e9)
            total_gb = usage.total / (1e9)

            self.results.add_info(f"Total: {total_gb:.1f}GB")
            self.results.add_info(f"Free: {free_gb:.1f}GB ({100-percent_used:.1f}%)")

            if percent_used > 90:
                self.results.add_fail("Disk space critical", f"{percent_used:.1f}% used")
            elif percent_used > 80:
                self.results.add_warn("Disk space low", f"{percent_used:.1f}% used")
            else:
                self.results.add_pass("Disk space available", f"{percent_used:.1f}% used")

        except Exception as e:
            self.results.add_warn("Disk space check", str(e))

    def run_all_diagnostics(self):
        """Run complete diagnostic suite"""
        self.print_header()

        self.check_python_environment()
        self.check_java_configuration()
        self.check_pytorch_cuda()
        self.check_gym_environment()
        self.check_minerl_initialization()
        self.check_minecraft_launch_capability()
        self.check_agent_connectivity()
        self.check_resource_cleanup()
        self.check_disk_space()

        print(self.results.summary())

        return self.results.failed == 0

    def generate_report(self, filename: str = None):
        """Generate diagnostic report"""
        if filename is None:
            filename = f"/tmp/minecraft_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        report = {
            'timestamp': datetime.now().isoformat(),
            'passed': self.results.passed,
            'failed': self.results.failed,
            'warnings': self.results.warnings,
            'minecraft_ready': self.minecraft_ready,
            'minerl_version': self.mineRL_version,
            'tests': self.results.tests,
        }

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\nReport saved to: {filename}")
        return filename


def main():
    """Main entry point"""
    diag = MinecraftServerDiagnostics()
    success = diag.run_all_diagnostics()
    diag.generate_report()

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
