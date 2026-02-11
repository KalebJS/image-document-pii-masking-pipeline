"""Pytest configuration and shared fixtures."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
import numpy as np


@pytest.fixture
def sample_document() -> Image.Image:
    """Create a sample document image for testing."""
    # Create white background
    img = Image.new("RGB", (800, 600), color="white")
    draw = ImageDraw.Draw(img)

    # Add some text
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font = ImageFont.load_default()

    draw.text((50, 50), "CONFIDENTIAL CONTRACT", fill="black", font=font)
    draw.text((50, 100), "Employee Name: [REDACTED]", fill="black", font=font)
    draw.text((100, 200), "Jane Doe", fill="black", font=font)
    draw.text((100, 300), "123-45-6789", fill="black", font=font)

    # Add noise to simulate scanning
    img_array = np.array(img)
    noise = np.random.normal(0, 10, img_array.shape)
    noisy = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(noisy)


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Create temporary output directory."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def sample_mask_regions() -> list[dict[str, any]]:
    """Create sample mask regions for testing."""
    return [
        {
            "bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 250},
            "replacement_text": "John Smith",
            "font_size": 24,
        },
        {
            "bbox": {"x1": 100, "y1": 300, "x2": 300, "y2": 350},
            "replacement_text": "555-123-4567",
            "font_size": 20,
        },
    ]
