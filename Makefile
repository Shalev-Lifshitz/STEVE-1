# Makefile for STEVE-1 development
# Modern Python development workflow automation

.PHONY: help install dev-install lint format type-check test test-cov clean docs

# Default target
help:
	@echo "STEVE-1 Development Commands"
	@echo "============================"
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install steve1 package"
	@echo "  make dev-install    Install with dev dependencies + pre-commit"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint           Run ruff linter (check only)"
	@echo "  make format         Auto-format code with ruff"
	@echo "  make type-check     Run mypy type checker"
	@echo "  make check-all      Run all checks (lint + type-check)"
	@echo ""
	@echo "Testing:"
	@echo "  make test           Run pytest"
	@echo "  make test-cov       Run pytest with coverage report"
	@echo "  make test-fast      Run pytest (skip slow tests)"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean          Remove build artifacts and cache"
	@echo "  make clean-data     Remove downloaded data (weights, datasets)"
	@echo ""
	@echo "Training:"
	@echo "  make download-weights  Download model weights and data"
	@echo ""
	@echo "Documentation:"
	@echo "  make docs           Generate documentation (if configured)"

# Installation targets
install:
	pip install -e .

dev-install:
	pip install -e ".[dev,train]"
	pre-commit install
	@echo ""
	@echo "✓ Development environment ready!"
	@echo "  Pre-commit hooks installed"
	@echo "  Run 'make check-all' to verify setup"

# Code quality targets
lint:
	@echo "Running ruff linter..."
	ruff check steve1/

lint-fix:
	@echo "Running ruff linter with auto-fix..."
	ruff check steve1/ --fix

format:
	@echo "Formatting code with ruff..."
	ruff format steve1/

type-check:
	@echo "Running mypy type checker..."
	mypy steve1/ --ignore-missing-imports

check-all: lint type-check
	@echo ""
	@echo "✓ All checks passed!"

# Testing targets
test:
	pytest tests/ -v

test-cov:
	@echo "Running tests with coverage..."
	pytest tests/ --cov=steve1 --cov-report=html --cov-report=term-missing
	@echo ""
	@echo "Coverage report generated in htmlcov/index.html"

test-fast:
	pytest tests/ -v -m "not slow"

test-integration:
	pytest tests/ -v -m "integration"

# Cleanup targets
clean:
	@echo "Cleaning build artifacts..."
	rm -rf build/ dist/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache .pytest_cache .ruff_cache
	rm -rf htmlcov/ .coverage
	@echo "✓ Cleanup complete"

clean-data:
	@echo "WARNING: This will delete downloaded weights and datasets!"
	@read -p "Continue? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		rm -rf data/weights data/prior_dataset data/visual_prompt_embeds; \
		echo "✓ Data cleaned"; \
	else \
		echo "Cancelled"; \
	fi

# Training and data targets
download-weights:
	@echo "Downloading model weights and data..."
	bash download_weights.sh

# Documentation target
docs:
	@echo "Documentation generation not yet configured"
	@echo "TODO: Add sphinx or mkdocs configuration"

# Development workflow
dev: dev-install
	@echo ""
	@echo "Development environment ready! Try:"
	@echo "  make test          # Run tests"
	@echo "  make lint          # Check code quality"
	@echo "  make format        # Format code"
