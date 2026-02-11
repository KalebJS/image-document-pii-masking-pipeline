# Project Structure

This document describes the organization of the PII masking project.

## Directory Layout

```
pii-masking/
├── src/pii_masking/              # Main package (src layout)
│   ├── __init__.py               # Package exports
│   ├── pipeline.py               # Main orchestration
│   ├── models.py                 # Data models (Pydantic)
│   ├── blending.py               # Paint by Example blending
│   ├── text_renderer.py          # AnyText text rendering
│   ├── degradation.py            # Degradation analysis/synthesis
│   └── utils.py                  # Utilities and logging
│
├── tests/                        # Test suite
│   ├── __init__.py
│   ├── conftest.py               # Pytest fixtures
│   ├── unit/                     # Unit tests
│   │   └── __init__.py
│   ├── property/                 # Property-based tests
│   │   └── __init__.py
│   ├── integration/              # Integration tests
│   │   ├── __init__.py
│   │   └── test_pipeline.py
│   └── fixtures/                 # Test data
│
├── examples/                     # Example scripts
│   └── basic_usage.py            # Basic usage example
│
├── scripts/                      # Utility scripts
│   └── download_models.py        # Download ML models
│
├── docs/                         # Documentation
│   ├── setup.md                  # Setup guide
│   ├── research.md               # Research background
│   ├── architecture.md           # Architecture overview
│   ├── test_results.md           # Test results
│   └── project_structure.md      # This file
│
├── .kiro/                        # Kiro specs
│   └── specs/
│       └── pii-masking-enhancements/
│           ├── requirements.md
│           ├── design.md
│           └── tasks.md
│
├── .venv/                        # Virtual environment (gitignored)
├── .mypy_cache/                  # Type checker cache (gitignored)
├── .pytest_cache/                # Pytest cache (gitignored)
│
├── pyproject.toml                # Project configuration
├── uv.lock                       # Dependency lock file
├── .python-version               # Python version (3.12)
├── .gitignore                    # Git ignore patterns
├── Makefile                      # Development commands
├── LICENSE                       # Apache 2.0 license
├── README.md                     # Project overview
└── CONTRIBUTING.md               # Contribution guidelines
```

## Key Files

### Configuration

- **pyproject.toml**: Project metadata, dependencies, tool configuration
- **uv.lock**: Locked dependency versions
- **.python-version**: Python version specification (3.12)
- **Makefile**: Common development commands

### Documentation

- **README.md**: Project overview and quick start
- **CONTRIBUTING.md**: Development guidelines
- **LICENSE**: Apache 2.0 license
- **docs/**: Detailed documentation

### Source Code

- **src/pii_masking/**: Main package using src layout
  - Prevents accidental imports from development directory
  - Ensures tests run against installed package
  - Standard Python packaging best practice

### Tests

- **tests/unit/**: Unit tests for individual components
- **tests/property/**: Property-based tests using hypothesis
- **tests/integration/**: End-to-end integration tests
- **tests/conftest.py**: Shared pytest fixtures

### Examples

- **examples/**: Example scripts demonstrating usage
- Runnable with: `uv run python examples/basic_usage.py`

### Scripts

- **scripts/**: Utility scripts for development
- **scripts/download_models.py**: Download and cache ML models

## Import Paths

With the src layout, imports use the package name:

```python
# Correct
from pii_masking import PIIMaskingPipeline
from pii_masking.models import BoundingBox, MaskRegion

# Incorrect (won't work with src layout)
from src.pii_masking import PIIMaskingPipeline
```

## Development Workflow

### Setup

```bash
# Install dependencies
uv sync --all-extras

# Verify installation
uv run python -c "from pii_masking import PIIMaskingPipeline; print('OK')"
```

### Running Code

```bash
# Run example
uv run python examples/basic_usage.py

# Run script
uv run python scripts/download_models.py

# Import in Python
uv run python
>>> from pii_masking import PIIMaskingPipeline
>>> pipeline = PIIMaskingPipeline()
```

### Testing

```bash
# All tests
uv run pytest

# Specific test directory
uv run pytest tests/unit/
uv run pytest tests/property/
uv run pytest tests/integration/

# With coverage
uv run pytest --cov=src --cov-report=html
```

### Code Quality

```bash
# Format
uv run black src tests examples

# Lint
uv run ruff check src tests examples

# Type check
uv run mypy src

# All checks
make all
```

## Package Distribution

### Building

```bash
# Build wheel and sdist
uv build

# Output in dist/
# - pii_masking-0.1.0-py3-none-any.whl
# - pii_masking-0.1.0.tar.gz
```

### Installing

```bash
# From source
uv pip install -e .

# From wheel
uv pip install dist/pii_masking-0.1.0-py3-none-any.whl

# From PyPI (when published)
uv pip install pii-masking
```

## Cache Directories

### Model Caches

- **HuggingFace**: `~/.cache/huggingface/`
  - Paint by Example models
  - Transformers models

- **AnyText**: `~/.cache/anytext/`
  - AnyText repository
  - AnyText model checkpoints

### Development Caches

- **.mypy_cache/**: Type checker cache
- **.pytest_cache/**: Pytest cache
- **__pycache__/**: Python bytecode cache

All caches are gitignored.

## Environment Variables

### Optional Configuration

- **PYTORCH_ENABLE_MPS_FALLBACK**: Enable MPS fallback (macOS)
- **CUDA_VISIBLE_DEVICES**: Select CUDA devices
- **HF_HOME**: Override HuggingFace cache directory
- **TRANSFORMERS_CACHE**: Override transformers cache

### Example

```bash
# Use specific GPU
export CUDA_VISIBLE_DEVICES=0

# Custom cache location
export HF_HOME=/data/models/huggingface

# Run with custom settings
uv run python examples/basic_usage.py
```

## Git Workflow

### Ignored Files

See `.gitignore` for complete list:

- Python caches (`__pycache__/`, `*.pyc`)
- Virtual environments (`.venv/`)
- IDE files (`.vscode/`, `.idea/`)
- Test outputs (`htmlcov/`, `.coverage`)
- Model files (`*.pth`, `*.ckpt`)
- Generated images (`*_masked.png`)

### Branches

- **main**: Stable releases
- **develop**: Development branch
- **feature/***: Feature branches
- **fix/***: Bug fix branches

## CI/CD (Future)

### GitHub Actions (Planned)

```yaml
# .github/workflows/test.yml
- Run tests on push
- Check code formatting
- Run type checker
- Generate coverage report
```

### Pre-commit Hooks (Planned)

```yaml
# .pre-commit-config.yaml
- black (formatting)
- ruff (linting)
- mypy (type checking)
```

## Deployment (Future)

### Docker

```dockerfile
# Dockerfile (planned)
FROM python:3.12-slim
COPY src/ /app/src/
RUN uv pip install /app
```

### PyPI

```bash
# Publish to PyPI (when ready)
uv build
uv publish
```

## Questions?

See [CONTRIBUTING.md](../CONTRIBUTING.md) for development guidelines.
