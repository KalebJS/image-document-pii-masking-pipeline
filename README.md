# PII Masking

A hybrid ML approach for masking PII in documents while preserving visual style and degradation characteristics.

## Features

- 🎨 **Style-Aware Text Rendering** - Full AnyText integration for text that matches document font, size, and style
- 🔍 **Degradation Preservation** - Maintains noise, blur, and compression artifacts from original document
- 🚀 **GPU Acceleration** - Supports CUDA and MPS (Apple Silicon) for 10-50x speedup with automatic device detection
- 🎯 **ML-Based Blending** - Paint by Example inpainting for seamless, style-aware integration
- 📦 **Modular Architecture** - Easy to extend and customize with lazy model loading
- ✅ **Production Ready** - Comprehensive testing with property-based tests and fail-fast error handling
- 💾 **Smart Caching** - Models cached locally after first download for faster subsequent runs
- 🧠 **Memory Efficient** - Automatic GPU memory management with cleanup and monitoring

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/pii-masking.git
cd pii-masking

# Install dependencies
uv sync

# Install with dev dependencies
uv sync --all-extras
```

### Basic Usage

```python
from pii_masking import PIIMaskingPipeline, MaskRegion, BoundingBox

# Initialize pipeline (auto-detects best device: CUDA > MPS > CPU)
pipeline = PIIMaskingPipeline(
    device="auto",  # or "cuda", "mps", "cpu"
    enable_degradation_matching=True,
    cache_dir="~/.cache/pii-masking",  # Optional: custom cache location
)

# Define regions to mask
regions = [
    MaskRegion(
        bbox=BoundingBox(x1=100, y1=200, x2=300, y2=250),
        replacement_text="John Smith",
        font_size=24,  # Optional: auto-inferred from bbox if not specified
    ),
    MaskRegion(
        bbox=BoundingBox(x1=100, y1=300, x2=300, y2=350),
        replacement_text="555-123-4567",
        font_size=20,
    ),
]

# Process document
result = pipeline.mask_document(
    image_path="contract.png",
    mask_regions=regions,
)

# Save result
result.save("contract_masked.png")

# Release GPU memory when done
pipeline.release_memory()
```

### Run Example

```bash
uv run python examples/basic_usage.py
```

## Advanced Features

### Device Selection and MPS Acceleration

The pipeline automatically detects and uses the best available device for optimal performance:

```python
# Automatic device selection (recommended)
pipeline = PIIMaskingPipeline(device="auto")  # Selects: CUDA > MPS > CPU

# Explicit device selection
pipeline = PIIMaskingPipeline(device="mps")   # Apple Silicon GPU
pipeline = PIIMaskingPipeline(device="cuda")  # NVIDIA GPU
pipeline = PIIMaskingPipeline(device="cpu")   # CPU fallback
```

**MPS (Metal Performance Shaders) Support:**
- Optimized for Apple Silicon (M1, M2, M3, etc.)
- Requires macOS 12.3+ and PyTorch 2.0+
- Provides 10-30x speedup over CPU
- Automatically uses float32 precision for compatibility
- Falls back to CPU if MPS is unavailable with warning

**Performance Comparison:**
- CPU: ~30-60 seconds per region
- MPS (Apple Silicon): ~2-5 seconds per region
- CUDA (NVIDIA GPU): ~1-3 seconds per region

### Paint by Example Integration

The pipeline uses Paint by Example for ML-based inpainting that seamlessly blends rendered text into documents:

```python
pipeline = PIIMaskingPipeline(
    device="auto",
    paint_by_example_model="runwayml/stable-diffusion-inpainting",  # Default model
    enable_ml_blending=True,  # Use Paint by Example (default)
)

# Paint by Example automatically:
# - Matches surrounding texture and style
# - Preserves document degradation (noise, blur, artifacts)
# - Blends edges seamlessly with context-aware inpainting
# - Uses the source image as a style reference
```

**Key Benefits:**
- Style-aware blending matches document characteristics
- Preserves compression artifacts and paper texture
- Seamless edge transitions (no visible boundaries)
- Handles complex backgrounds (watermarks, patterns, etc.)

### AnyText Integration

Full AnyText model integration provides high-quality text rendering with automatic style matching:

```python
pipeline = PIIMaskingPipeline(
    device="auto",
    anytext_model_path=None,  # Uses default checkpoint
)

# AnyText automatically:
# - Extracts font characteristics from surrounding text
# - Matches text style, weight, and degradation
# - Infers font size from bounding box if not specified
# - Applies document-specific degradation patterns

# Font size inference (when not specified)
region = MaskRegion(
    bbox=BoundingBox(x1=100, y1=200, x2=300, y2=250),  # Height: 50px
    replacement_text="John Smith",
    # font_size automatically inferred as ~30-40px (0.6-0.8 of height)
)
```

**Style Matching Features:**
- Automatic font family detection
- Size inference from bounding box dimensions
- Degradation matching (blur, noise, compression)
- Handles various document types (scanned, digital, photos)

### Model Caching and Management

Models are automatically cached after first download for faster subsequent runs:

```python
# Default cache location: ~/.cache/huggingface/ (Paint by Example)
#                        ~/.cache/anytext/ (AnyText)

# Custom cache directory
pipeline = PIIMaskingPipeline(
    device="auto",
    cache_dir="/path/to/custom/cache",  # Store models here
)

# Models are cached automatically:
# - First run: Downloads models (~4-6 GB total)
# - Subsequent runs: Loads from cache (fast startup)
# - Corrupted models: Automatically re-downloaded
# - Cache validation: Checksums verify integrity
```

**Cache Management:**
```bash
# Check cache size
du -sh ~/.cache/huggingface/
du -sh ~/.cache/anytext/

# Clear cache if needed
rm -rf ~/.cache/huggingface/hub/models--runwayml--stable-diffusion-inpainting
rm -rf ~/.cache/anytext/
```

### Memory Management

The pipeline provides explicit memory management for GPU resources:

```python
# Process multiple documents
for doc_path in document_paths:
    result = pipeline.mask_document(doc_path, regions)
    result.save(f"{doc_path}_masked.png")

# Release GPU memory when done
pipeline.release_memory()

# Memory monitoring (automatic)
# - Logs warnings when GPU memory exceeds 80%
# - Clears intermediate tensors after each region
# - Reuses loaded models across regions (no reloading)
```

**Memory Optimization:**
- Lazy model loading (models loaded only when needed)
- Automatic tensor cleanup after each region
- Model reuse across multiple regions
- Explicit `release_memory()` for batch processing

### Error Handling

The pipeline follows a fail-fast approach with clear error messages:

```python
from pii_masking.exceptions import (
    ModelLoadError,
    ModelInferenceError,
    RenderError,
    DeviceUnavailableError,
    NetworkError,
)

try:
    pipeline = PIIMaskingPipeline(device="cuda")
    result = pipeline.mask_document("doc.png", regions)
except DeviceUnavailableError as e:
    # CUDA not available - try MPS or CPU
    print(f"Device error: {e}")
    pipeline = PIIMaskingPipeline(device="auto")
except ModelLoadError as e:
    # Model failed to load - check network/disk space
    print(f"Model loading failed: {e}")
except ModelInferenceError as e:
    # Inference failed - check input dimensions/memory
    print(f"Inference error: {e}")
except RenderError as e:
    # Text rendering failed - check AnyText setup
    print(f"Rendering error: {e}")
except NetworkError as e:
    # Network error during model download
    print(f"Network error: {e}")
```

**Error Handling Principles:**
- **No silent failures**: All errors raise exceptions with context
- **No fallbacks**: System fails explicitly rather than degrading quality
- **Clear messages**: Errors include actionable suggestions
- **Automatic retries**: Network errors retry with exponential backoff (3 attempts)
- **Structured logging**: All errors logged with full context using structlog

**Common Error Scenarios:**
- `DeviceUnavailableError`: Requested GPU not available → Use `device="auto"`
- `ModelLoadError`: Model download failed → Check network/disk space
- `ModelInferenceError`: Out of GPU memory → Use CPU or smaller batch size
- `RenderError`: AnyText rendering failed → Check model setup
- `NetworkError`: Download timeout → Retry or check connection

## Architecture

The pipeline follows a hybrid approach combining classical and ML techniques:

```
Document + Mask Regions
    ↓
[Device Selection] → Auto-detect CUDA/MPS/CPU
    ↓
[Degradation Analysis] → Extract noise, blur, artifacts
    ↓
[AnyText Rendering] → Generate styled replacement text
    ↓
[Degradation Synthesis] → Apply matching degradation
    ↓
[Paint by Example] → Seamlessly blend into document
    ↓
Masked Document
```

## Project Structure

```
pii-masking/
├── src/pii_masking/          # Main package
│   ├── pipeline.py           # Main orchestration
│   ├── text_renderer.py      # AnyText integration
│   ├── blending.py           # Paint by Example blending
│   ├── degradation.py        # Degradation analysis/synthesis
│   ├── models.py             # Data models (Pydantic)
│   └── utils.py              # Utilities
├── tests/                    # Test suite
│   ├── unit/                 # Unit tests
│   ├── property/             # Property-based tests
│   └── integration/          # Integration tests
├── examples/                 # Example scripts
├── docs/                     # Documentation
│   ├── setup.md             # Detailed setup guide
│   ├── research.md          # Research background
│   └── test_results.md      # Test results
└── .kiro/specs/             # Feature specifications
```

## Development

### Setup Development Environment

```bash
# Install with dev dependencies
uv sync --all-extras

# Run tests
uv run pytest

# Run with coverage
uv run pytest --cov=src --cov-report=html

# Format code
uv run black src tests examples

# Lint
uv run ruff check src tests examples

# Type check
uv run mypy src
```

### Running Tests

```bash
# All tests
uv run pytest

# Unit tests only
uv run pytest tests/unit/

# Property-based tests
uv run pytest tests/property/

# Integration tests
uv run pytest tests/integration/

# With coverage
uv run pytest --cov=src --cov-report=term-missing
```

## Documentation

- [Setup Guide](docs/setup.md) - Detailed installation and configuration
- [Research Background](docs/research.md) - ML approaches and model selection
- [Contributing](CONTRIBUTING.md) - Development guidelines
- [Test Results](docs/test_results.md) - Current test status

## Requirements

- Python 3.12+
- PyTorch 2.0+ (with CUDA 11.8+ or MPS support for GPU acceleration)
- 8GB+ RAM (16GB+ recommended for GPU)
- 10GB+ disk space for model cache
- macOS 12.3+ (for MPS support on Apple Silicon)
- CUDA 11.8+ (for NVIDIA GPU support)

## License

Apache 2.0 - See [LICENSE](LICENSE) for details.

All dependencies are commercially friendly:
- AnyText (Apache 2.0)
- Diffusers (Apache 2.0)
- OpenCV (Apache 2.0)
- PyTorch (BSD)
- Pydantic (MIT)

## Citation

If you use this project in your research, please cite:

```bibtex
@software{pii_masking_2024,
  title = {PII Masking with Style-Preserving Inpainting},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/pii-masking}
}
```

## Acknowledgments

This project builds on:
- [AnyText](https://github.com/tyxsspa/AnyText) - Text rendering with style
- [Paint by Example](https://github.com/Fantasy-Studio/Paint-by-Example) - Exemplar-based inpainting
- [Diffusers](https://github.com/huggingface/diffusers) - Diffusion models library

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Support

- 🐛 [Report bugs](https://github.com/yourusername/pii-masking/issues)
- 💡 [Request features](https://github.com/yourusername/pii-masking/issues)
- 💬 [Ask questions](https://github.com/yourusername/pii-masking/discussions)
