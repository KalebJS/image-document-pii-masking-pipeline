# PII Masking Application

A hybrid approach for masking PII in documents while preserving visual style and degradation characteristics.

## Architecture

This system uses a multi-stage pipeline:

1. **Text Rendering with Style** - AnyText for style-aware text generation
2. **Degradation Analysis** - Extract noise, blur, and artifact characteristics
3. **Degradation Synthesis** - Apply matching degradation to rendered text
4. **Final Blending** - Paint by Example or IP-Adapter for seamless integration

## Features

- ✅ Preserves document degradation (noise, blur, compression artifacts)
- ✅ Style-aware text replacement
- ✅ Commercially licensed (Apache 2.0 + MIT)
- ✅ Modular pipeline architecture
- ✅ Python 3.12+ with modern type hints
- ✅ Structured logging with structlog

## Installation

```bash
# Install dependencies
uv sync

# Download models (first run)
uv run python -m pii_masking.setup
```

## Usage

```python
from pii_masking import PIIMaskingPipeline

# Initialize pipeline
pipeline = PIIMaskingPipeline()

# Mask PII in document
result = pipeline.mask_document(
    image_path="contract.png",
    masks=[
        {"bbox": (100, 200, 300, 250), "replacement": "John Smith"},
        {"bbox": (100, 300, 300, 350), "replacement": "555-123-4567"},
    ]
)

# Save result
result.save("contract_masked.png")
```

## Project Structure

```
pii_masking/
├── __init__.py
├── pipeline.py          # Main orchestration
├── text_renderer.py     # AnyText integration
├── degradation.py       # Degradation analysis & synthesis
├── blending.py          # Paint by Example / IP-Adapter
├── models.py            # Data models
└── utils.py             # Utilities

tests/
├── test_pipeline.py
├── test_degradation.py
└── fixtures/
```

## License

Apache 2.0 (compatible with all dependencies)

## Dependencies

- AnyText (Apache 2.0) - Text rendering with style
- Diffusers (Apache 2.0) - Paint by Example
- OpenCV (Apache 2.0) - Image processing
- PyTorch (BSD) - Deep learning
