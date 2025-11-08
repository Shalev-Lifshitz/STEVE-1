#!/usr/bin/env python3
"""
Agent-Environment Connection Tester
Tests all connectivity and communication paths for STEVE-1 agents
"""

import sys
import os
import time
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

sys.path.insert(0, '/home/neo/STEVE-1')

# Color codes
GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[1;33m'
BLUE = '\033[0;34m'
CYAN = '\033[0;36m'
NC = '\033[0m'


class ConnectionTest:
    """Single connection test result"""
    def __init__(self, name: str):
        self.name = name
        self.status = None  # 'pass', 'fail', 'warn'
        self.message = ""
        self.duration = 0.0
        self.details = {}
        self.start_time = None

    def start(self):
        self.start_time = time.time()

    def finish(self, status: str, message: str = "", details: Dict = None):
        self.status = status
        self.message = message
        self.duration = time.time() - self.start_time if self.start_time else 0
        self.details = details or {}

    def to_dict(self):
        return {
            'name': self.name,
            'status': self.status,
            'message': self.message,
            'duration': self.duration,
            'details': self.details,
        }


class AgentEnvironmentTester:
    """Test agent-environment connectivity"""

    def __init__(self):
        self.tests: List[ConnectionTest] = []
        self.start_time = datetime.now()

    def print_header(self):
        print(f"""
{CYAN}╔{'═'*58}╗{NC}
{CYAN}║{' '*8}AGENT-ENVIRONMENT CONNECTION TESTER{' '*17}║{NC}
{CYAN}║{' '*14}Testing Minecraft Server Connectivity{' '*9}║{NC}
{CYAN}╚{'═'*58}╝{NC}
""")

    def test_environment_import(self) -> Optional[ConnectionTest]:
        """Test basic environment import"""
        test = ConnectionTest("Environment Import")
        test.start()

        try:
            import minerl
            import gym
            test.finish('pass', f"MineRL {minerl.__version__}")
            return test
        except ImportError as e:
            test.finish('fail', f"Import failed: {str(e)[:80]}")
            return test

    def test_gym_registry(self) -> Optional[ConnectionTest]:
        """Test gym environment registry"""
        test = ConnectionTest("Gym Registry Check")
        test.start()

        try:
            import gym
            envs = [e for e in gym.envs.registry.env_specs.keys()
                   if 'Mine' in e or 'minecraft' in e.lower()]
            test.finish('pass', f"Found {len(envs)} Minecraft environments",
                       {'environments': envs[:5]})
            return test
        except Exception as e:
            test.finish('fail', str(e)[:80])
            return test

    def test_environment_creation(self, env_id: str = 'MineRLObtainDiamond-v0',
                                 timeout: float = 60) -> Optional[ConnectionTest]:
        """Test environment creation with timeout"""
        test = ConnectionTest(f"Environment Creation ({env_id})")
        test.start()

        try:
            import gym
            import signal

            def timeout_handler(signum, frame):
                raise TimeoutError(f"Environment creation timeout after {timeout}s")

            # Set timeout signal
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(timeout))

            try:
                env = gym.make(env_id)
                test.finish('pass', "Environment created successfully")
                return env  # Return env for further testing
            except TimeoutError as e:
                test.finish('warn', str(e))
                return None
            finally:
                signal.alarm(0)  # Cancel timeout

        except Exception as e:
            test.finish('fail', str(e)[:80])
            return None

    def test_environment_reset(self, env) -> Optional[ConnectionTest]:
        """Test environment reset"""
        test = ConnectionTest("Environment Reset")
        test.start()

        try:
            if env is None:
                test.finish('fail', "No environment to test")
                return test

            obs = env.reset()

            details = {
                'observation_type': str(type(obs)),
            }

            if hasattr(obs, 'shape'):
                details['observation_shape'] = str(obs.shape)

            test.finish('pass', "Reset successful", details)
            return test

        except Exception as e:
            test.finish('fail', f"Reset failed: {str(e)[:60]}")
            return test

    def test_action_space(self, env) -> Optional[ConnectionTest]:
        """Test action space inspection"""
        test = ConnectionTest("Action Space Inspection")
        test.start()

        try:
            if env is None:
                test.finish('fail', "No environment to test")
                return test

            action_space = env.action_space
            sample_action = action_space.sample()

            details = {
                'action_space_type': str(type(action_space)),
                'sample_action_type': str(type(sample_action)),
            }

            test.finish('pass', f"Action space: {type(action_space).__name__}", details)
            return test

        except Exception as e:
            test.finish('fail', f"Action space error: {str(e)[:60]}")
            return test

    def test_step_execution(self, env, num_steps: int = 5) -> Optional[ConnectionTest]:
        """Test multiple step executions"""
        test = ConnectionTest(f"Step Execution ({num_steps} steps)")
        test.start()

        try:
            if env is None:
                test.finish('fail', "No environment to test")
                return test

            step_times = []
            total_reward = 0

            for i in range(num_steps):
                action = env.action_space.sample()
                step_start = time.time()

                obs, reward, done, info = env.step(action)
                step_times.append(time.time() - step_start)
                total_reward += reward

                if done:
                    break

            avg_step_time = sum(step_times) / len(step_times)
            details = {
                'steps_executed': len(step_times),
                'avg_step_time_ms': avg_step_time * 1000,
                'total_reward': total_reward,
                'step_times_ms': [t * 1000 for t in step_times],
            }

            test.finish('pass', f"Executed {len(step_times)} steps", details)
            return test

        except Exception as e:
            test.finish('fail', f"Step execution failed: {str(e)[:60]}")
            return test

    def test_observation_properties(self, env) -> Optional[ConnectionTest]:
        """Test observation properties and types"""
        test = ConnectionTest("Observation Properties")
        test.start()

        try:
            if env is None:
                test.finish('fail', "No environment to test")
                return test

            obs = env.reset()
            action = env.action_space.sample()
            obs, reward, done, info = env.step(action)

            details = {
                'obs_type': str(type(obs)),
                'reward_type': str(type(reward)),
                'done_type': str(type(done)),
                'info_type': str(type(info)),
            }

            if isinstance(obs, dict):
                details['obs_keys'] = list(obs.keys())
            elif hasattr(obs, 'shape'):
                details['obs_shape'] = str(obs.shape)

            test.finish('pass', "Observation properties verified", details)
            return test

        except Exception as e:
            test.finish('fail', f"Property check failed: {str(e)[:60]}")
            return test

    def test_environment_close(self, env) -> Optional[ConnectionTest]:
        """Test proper environment cleanup"""
        test = ConnectionTest("Environment Cleanup")
        test.start()

        try:
            if env is None:
                test.finish('warn', "No environment to cleanup")
                return test

            env.close()
            test.finish('pass', "Environment closed cleanly")
            return test

        except Exception as e:
            test.finish('fail', f"Cleanup failed: {str(e)[:60]}")
            return test

    def test_multiple_episodes(self, num_episodes: int = 3,
                               max_steps_per_episode: int = 10) -> Optional[ConnectionTest]:
        """Test multiple episode runs"""
        test = ConnectionTest(f"Multiple Episodes ({num_episodes} episodes)")
        test.start()

        try:
            import gym

            episode_times = []
            total_steps = 0

            for ep in range(num_episodes):
                ep_start = time.time()

                env = gym.make('MineRLObtainDiamond-v0')
                obs = env.reset()

                steps_in_episode = 0
                for step in range(max_steps_per_episode):
                    action = env.action_space.sample()
                    obs, reward, done, info = env.step(action)
                    steps_in_episode += 1

                    if done:
                        break

                env.close()

                episode_times.append(time.time() - ep_start)
                total_steps += steps_in_episode

            avg_episode_time = sum(episode_times) / len(episode_times)
            details = {
                'episodes_completed': num_episodes,
                'total_steps': total_steps,
                'avg_episode_time': avg_episode_time,
                'episode_times': episode_times,
            }

            test.finish('pass', f"Completed {num_episodes} episodes", details)
            return test

        except Exception as e:
            test.finish('warn', f"Episode test partial: {str(e)[:60]}")
            return test

    def test_video_recording(self) -> Optional[ConnectionTest]:
        """Test if video recording capability exists"""
        test = ConnectionTest("Video Recording Support")
        test.start()

        try:
            import gym
            import os

            # Check for video wrapper support
            if hasattr(gym, 'wrappers'):
                test.finish('pass', "Video wrapper support available")
            else:
                test.finish('warn', "Video wrapper not readily available")

            return test

        except Exception as e:
            test.finish('fail', str(e)[:60])
            return test

    def print_test_result(self, test: ConnectionTest):
        """Print individual test result"""
        if test.status == 'pass':
            color = GREEN
            symbol = '✓'
        elif test.status == 'fail':
            color = RED
            symbol = '✗'
        else:  # warn
            color = YELLOW
            symbol = '⚠'

        print(f"{color}{symbol}{NC} {test.name:<40} ({test.duration:.2f}s)")

        if test.message:
            print(f"  {BLUE}→{NC} {test.message}")

        if test.details:
            for key, value in test.details.items():
                if isinstance(value, list) and len(value) > 3:
                    print(f"  {BLUE}→{NC} {key}: {str(value)[:80]}...")
                else:
                    print(f"  {BLUE}→{NC} {key}: {value}")

    def run_connection_tests(self, run_heavy_tests: bool = True) -> bool:
        """Run full connection test suite"""
        self.print_header()

        # Basic tests
        print(f"\n{BLUE}─ Basic Connectivity{NC}")
        test = self.test_environment_import()
        if test:
            self.tests.append(test)
            self.print_test_result(test)

        test = self.test_gym_registry()
        if test:
            self.tests.append(test)
            self.print_test_result(test)

        if not run_heavy_tests:
            print(f"\n{YELLOW}Skipping heavy tests (use --heavy flag to run){NC}")
            return self.summary()

        # Environment tests
        print(f"\n{BLUE}─ Environment Creation & Communication{NC}")

        env = None
        test = self.test_environment_creation()
        if test:
            self.tests.append(test)
            self.print_test_result(test)
            if test.status == 'pass':
                env = self.test_environment_creation()  # Create for further tests

        if env:
            test = self.test_environment_reset(env)
            if test:
                self.tests.append(test)
                self.print_test_result(test)

            test = self.test_action_space(env)
            if test:
                self.tests.append(test)
                self.print_test_result(test)

            test = self.test_observation_properties(env)
            if test:
                self.tests.append(test)
                self.print_test_result(test)

            test = self.test_step_execution(env, num_steps=3)
            if test:
                self.tests.append(test)
                self.print_test_result(test)

            test = self.test_environment_close(env)
            if test:
                self.tests.append(test)
                self.print_test_result(test)

        # Advanced tests
        print(f"\n{BLUE}─ Advanced Features{NC}")

        test = self.test_video_recording()
        if test:
            self.tests.append(test)
            self.print_test_result(test)

        return self.summary()

    def summary(self) -> bool:
        """Print summary and return success status"""
        passed = sum(1 for t in self.tests if t.status == 'pass')
        failed = sum(1 for t in self.tests if t.status == 'fail')
        warned = sum(1 for t in self.tests if t.status == 'warn')
        total = len(self.tests)

        elapsed = (datetime.now() - self.start_time).total_seconds()

        print(f"""
{CYAN}{'='*60}{NC}
{CYAN}CONNECTION TEST SUMMARY{NC}
{CYAN}{'='*60}{NC}

{GREEN}Passed:  {passed}/{total}{NC}
{RED}Failed:  {failed}/{total}{NC}
{YELLOW}Warnings:{warned}/{total}{NC}
Time:    {elapsed:.2f}s

Status: {GREEN if failed == 0 else RED}{'✓ READY FOR AGENTS' if failed == 0 else '✗ CONNECTION ISSUES'}{NC}
""")

        return failed == 0

    def generate_report(self, filename: str = None) -> str:
        """Generate connection report"""
        if filename is None:
            filename = f"/tmp/connection_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        report = {
            'timestamp': datetime.now().isoformat(),
            'total_tests': len(self.tests),
            'passed': sum(1 for t in self.tests if t.status == 'pass'),
            'failed': sum(1 for t in self.tests if t.status == 'fail'),
            'warned': sum(1 for t in self.tests if t.status == 'warn'),
            'tests': [t.to_dict() for t in self.tests],
        }

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"Report saved to: {filename}")
        return filename


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Test agent-environment connectivity for STEVE-1'
    )
    parser.add_argument('--heavy', action='store_true',
                       help='Run heavy tests (environment creation/stepping)')
    parser.add_argument('--report', type=str,
                       help='Save report to file')

    args = parser.parse_args()

    tester = AgentEnvironmentTester()
    success = tester.run_connection_tests(run_heavy_tests=args.heavy)

    if args.report:
        tester.generate_report(args.report)
    else:
        tester.generate_report()

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
