# Setup Guide

## Quick Start

```bash
# Install dependencies
uv sync

# Run example
uv run python main.py

# Run tests
uv run pytest
```

## Full Setup with AnyText

For production use with full AnyText integration:

### 1. Install Dependencies

```bash
uv sync
```

### 2. Clone and Setup AnyText

```bash
# Clone AnyText repository
git clone https://github.com/tyxsspa/AnyText.git external/AnyText
cd external/AnyText

# Download Arial Unicode font (required)
# Place arialuni.ttf in external/AnyText/font/Arial_Unicode.ttf

# Install AnyText dependencies
uv pip install -r requirements.txt
```

### 3. Download Models

```bash
# AnyText models will be downloaded automatically on first run
# They are cached in ~/.cache/modelscope/hub

# For Paint by Example, models download automatically from HuggingFace
```

### 4. GPU Setup (Optional but Recommended)

```bash
# Ensure CUDA is installed
nvidia-smi

# Install PyTorch with CUDA support
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Configuration

Edit pipeline configuration in your code:

```python
pipeline = PIIMaskingPipeline(
    device="cuda",  # or "cpu"
    anytext_model_path="path/to/anytext/checkpoint",
    paint_by_example_model="runwayml/stable-diffusion-inpainting",
    enable_degradation_matching=True,
    degradation_strength=1.0,
)
```

## Testing

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=pii_masking

# Run specific test
uv run pytest tests/test_pipeline.py::test_pipeline_initialization
```

## Development

```bash
# Format code
uv run black pii_masking tests

# Lint
uv run ruff check pii_masking tests

# Type check
uv run mypy pii_masking
```

## Troubleshooting

### CUDA Out of Memory

```python
# Use CPU instead
pipeline = PIIMaskingPipeline(device="cpu")

# Or reduce batch size / image resolution
```

### AnyText Not Found

The current implementation uses a fallback text renderer. To use full AnyText:

1. Clone AnyText repository
2. Add to Python path
3. Update `text_renderer.py` to import AnyText modules

### Font Issues

```python
# Specify custom font path
mask_region = MaskRegion(
    bbox=BoundingBox(x1=100, y1=200, x2=300, y2=250),
    replacement_text="John Smith",
    font_size=24,
)
```

## Performance Tips

1. **Use GPU**: 10-50x faster than CPU
2. **Batch processing**: Process multiple regions together
3. **Simple blending**: Use `use_simple_blending=True` for faster results
4. **Disable degradation matching**: Set `enable_degradation_matching=False` for speed

## License Compliance

This project uses:
- AnyText (Apache 2.0)
- Diffusers (Apache 2.0)
- OpenCV (Apache 2.0)
- PyTorch (BSD)

All dependencies are commercially friendly. See `license_analysis.md` for details.
