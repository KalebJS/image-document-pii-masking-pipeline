.PHONY: help install test lint format type-check clean docs

help:
	@echo "Available commands:"
	@echo "  make install      - Install dependencies"
	@echo "  make test         - Run tests"
	@echo "  make test-cov     - Run tests with coverage"
	@echo "  make lint         - Run linter"
	@echo "  make format       - Format code"
	@echo "  make type-check   - Run type checker"
	@echo "  make clean        - Clean generated files"
	@echo "  make all          - Format, lint, type-check, and test"

install:
	uv sync --all-extras

test:
	uv run pytest

test-cov:
	uv run pytest --cov=src --cov-report=html --cov-report=term-missing

lint:
	uv run ruff check src tests examples

format:
	uv run black src tests examples
	uv run ruff check --fix src tests examples

type-check:
	uv run mypy src

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf .pytest_cache .mypy_cache .coverage htmlcov dist build *.egg-info

all: format lint type-check test
