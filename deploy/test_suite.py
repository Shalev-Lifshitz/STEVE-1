#!/usr/bin/env python3
"""
STEVE-1 Comprehensive Test Suite

Tests agent capabilities across different task difficulties.
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class TestCase:
    """Definition of a test case"""
    name: str
    prompt: str
    difficulty: str  # easy, medium, hard
    expected_behaviors: List[str]
    max_steps: int = 1000


@dataclass
class TestResult:
    """Result of a test case execution"""
    test_name: str
    prompt: str
    difficulty: str
    passed: bool
    duration_seconds: float
    steps_completed: int
    video_path: str
    error: str = None

    def to_dict(self):
        return asdict(self)


# Test cases organized by difficulty
TEST_CASES = {
    'easy': [
        TestCase(
            name="walk_forward",
            prompt="walk forward",
            difficulty="easy",
            expected_behaviors=["forward movement"],
            max_steps=500
        ),
        TestCase(
            name="look_around",
            prompt="look around",
            difficulty="easy",
            expected_behaviors=["camera movement"],
            max_steps=500
        ),
        TestCase(
            name="jump",
            prompt="jump",
            difficulty="easy",
            expected_behaviors=["jumping"],
            max_steps=300
        ),
    ],
    'medium': [
        TestCase(
            name="chop_tree",
            prompt="chop down a tree",
            difficulty="medium",
            expected_behaviors=["movement", "attacking", "tree breaking"],
            max_steps=2000
        ),
        TestCase(
            name="collect_wood",
            prompt="collect wood",
            difficulty="medium",
            expected_behaviors=["movement", "tree breaking", "item collection"],
            max_steps=2000
        ),
        TestCase(
            name="craft_planks",
            prompt="craft wooden planks",
            difficulty="medium",
            expected_behaviors=["inventory management", "crafting"],
            max_steps=2000
        ),
    ],
    'hard': [
        TestCase(
            name="build_house",
            prompt="build a small house",
            difficulty="hard",
            expected_behaviors=["gathering", "crafting", "building", "planning"],
            max_steps=5000
        ),
        TestCase(
            name="make_tools",
            prompt="make a wooden pickaxe",
            difficulty="hard",
            expected_behaviors=["gathering", "crafting", "tool usage"],
            max_steps=5000
        ),
        TestCase(
            name="mine_stone",
            prompt="mine stone blocks",
            difficulty="hard",
            expected_behaviors=["tool crafting", "mining", "resource gathering"],
            max_steps=5000
        ),
    ]
}


class TestSuite:
    """Run comprehensive test suite"""

    def __init__(self, output_dir: str = "test_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results: List[TestResult] = []

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(self.output_dir / 'test_suite.log')
            ]
        )
        self.logger = logging.getLogger('steve1.tests')

    def run_test_case(self, test: TestCase) -> TestResult:
        """
        Run a single test case

        Args:
            test: Test case definition

        Returns:
            TestResult with execution details
        """
        self.logger.info(f"Running test: {test.name} ({test.difficulty})")
        self.logger.info(f"Prompt: '{test.prompt}'")

        start_time = time.time()

        try:
            # Import here to avoid issues if not in correct environment
            from deploy.launcher import ProductionLauncher

            # Create launcher with test configuration
            launcher = ProductionLauncher()

            # Override max steps
            launcher.config['agent']['gameplay_length'] = test.max_steps

            # Run agent
            status = launcher.launch_single_agent(
                prompt=test.prompt,
                agent_id=f"test_{test.name}"
            )

            # Create result
            duration = time.time() - start_time
            passed = status.status == "completed"

            result = TestResult(
                test_name=test.name,
                prompt=test.prompt,
                difficulty=test.difficulty,
                passed=passed,
                duration_seconds=duration,
                steps_completed=status.steps_completed,
                video_path=status.video_path or "",
                error=status.error
            )

            self.logger.info(f"Test {test.name}: {'PASSED' if passed else 'FAILED'}")

        except Exception as e:
            self.logger.error(f"Test {test.name} failed with exception: {e}")

            result = TestResult(
                test_name=test.name,
                prompt=test.prompt,
                difficulty=test.difficulty,
                passed=False,
                duration_seconds=time.time() - start_time,
                steps_completed=0,
                video_path="",
                error=str(e)
            )

        self.results.append(result)
        return result

    def run_difficulty_level(self, difficulty: str):
        """
        Run all tests for a difficulty level

        Args:
            difficulty: Difficulty level (easy, medium, hard)
        """
        if difficulty not in TEST_CASES:
            self.logger.error(f"Unknown difficulty: {difficulty}")
            return

        tests = TEST_CASES[difficulty]
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Running {difficulty.upper()} tests ({len(tests)} cases)")
        self.logger.info(f"{'='*60}\n")

        for test in tests:
            self.run_test_case(test)

    def run_all_tests(self):
        """Run complete test suite"""
        self.logger.info("\n" + "="*60)
        self.logger.info("STEVE-1 Comprehensive Test Suite")
        self.logger.info("="*60 + "\n")

        for difficulty in ['easy', 'medium', 'hard']:
            self.run_difficulty_level(difficulty)

    def generate_report(self):
        """Generate test report"""
        # Save results to JSON
        results_file = self.output_dir / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        with open(results_file, 'w') as f:
            json.dump(
                [r.to_dict() for r in self.results],
                f,
                indent=2
            )

        # Print summary
        print("\n" + "="*60)
        print("Test Suite Results")
        print("="*60 + "\n")

        # Overall stats
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed

        print(f"Total tests: {total}")
        print(f"Passed: {passed} ({passed/total*100:.1f}%)")
        print(f"Failed: {failed} ({failed/total*100:.1f}%)")

        # By difficulty
        for difficulty in ['easy', 'medium', 'hard']:
            difficulty_results = [r for r in self.results if r.difficulty == difficulty]
            if difficulty_results:
                difficulty_passed = sum(1 for r in difficulty_results if r.passed)
                print(f"\n{difficulty.upper()}: {difficulty_passed}/{len(difficulty_results)} passed")

        # Individual results
        print("\n" + "-"*60)
        print("Individual Test Results")
        print("-"*60 + "\n")

        for result in self.results:
            status = "✓ PASS" if result.passed else "✗ FAIL"
            print(f"[{status}] {result.test_name} ({result.difficulty})")
            print(f"  Prompt: '{result.prompt}'")
            print(f"  Duration: {result.duration_seconds:.1f}s")
            print(f"  Steps: {result.steps_completed}")

            if result.video_path:
                print(f"  Video: {result.video_path}")

            if result.error:
                print(f"  Error: {result.error}")

            print()

        print("="*60)
        print(f"Full results saved to: {results_file}")
        print("="*60 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="STEVE-1 Test Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--difficulty',
        choices=['easy', 'medium', 'hard', 'all'],
        default='all',
        help='Run tests for specific difficulty level'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='test_results',
        help='Output directory for results'
    )

    args = parser.parse_args()

    # Create test suite
    suite = TestSuite(output_dir=args.output_dir)

    # Run tests
    if args.difficulty == 'all':
        suite.run_all_tests()
    else:
        suite.run_difficulty_level(args.difficulty)

    # Generate report
    suite.generate_report()


if __name__ == '__main__':
    main()
