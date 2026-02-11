"""Tests for PII masking pipeline."""

import pytest
from PIL import Image

from pii_masking.models import BoundingBox, MaskRegion
from pii_masking.pipeline import PIIMaskingPipeline


@pytest.fixture
def test_image(tmp_path):
    """Create a test image."""
    img = Image.new("RGB", (400, 300), color="white")
    img_path = tmp_path / "test.png"
    img.save(img_path)
    return img_path


@pytest.fixture
def mask_regions():
    """Create test mask regions."""
    return [
        MaskRegion(
            bbox=BoundingBox(x1=50, y1=50, x2=200, y2=100),
            replacement_text="Test Name",
        ),
    ]


def test_pipeline_initialization():
    """Test pipeline can be initialized."""
    pipeline = PIIMaskingPipeline(device="cpu")
    assert pipeline is not None
    assert pipeline.config["device"] == "cpu"


def test_mask_document(test_image, mask_regions):
    """Test document masking."""
    from unittest.mock import patch
    
    pipeline = PIIMaskingPipeline(
        device="cpu",
        enable_degradation_matching=False,  # Faster for testing
        enable_ml_blending=False,  # Faster for testing
    )

    # Mock AnyText render to avoid needing actual model
    with patch('pii_masking.text_renderer.AnyTextModel.render') as mock_render:
        mock_render.return_value = Image.new("RGB", (400, 300), color="white")
        
        result = pipeline.mask_document(
            image_path=test_image,
            mask_regions=mask_regions,
        )

        assert result is not None
        assert result.image is not None
        assert len(result.masked_regions) == 1


def test_degradation_analysis(test_image, mask_regions):
    """Test degradation analysis."""
    from pii_masking.degradation import DegradationAnalyzer

    analyzer = DegradationAnalyzer()
    img = Image.open(test_image)

    characteristics = analyzer.analyze_region(img, mask_regions[0].bbox)

    assert characteristics.noise_level >= 0.0
    assert characteristics.blur_sigma >= 0.0
    assert 1 <= characteristics.jpeg_quality <= 100
