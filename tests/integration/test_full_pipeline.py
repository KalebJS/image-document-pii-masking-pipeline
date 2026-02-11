"""Integration tests for full pipeline with Paint by Example and AnyText."""

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

from pii_masking.models import BoundingBox, MaskRegion
from pii_masking.pipeline import PIIMaskingPipeline


@pytest.fixture
def realistic_test_image(tmp_path):
    """Create a realistic test image with text."""
    img = Image.new("RGB", (800, 600), color="white")
    draw = ImageDraw.Draw(img)
    
    # Add some text that looks like a document
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font = ImageFont.load_default()
    
    draw.text((50, 50), "Name: John Doe", fill="black", font=font)
    draw.text((50, 100), "SSN: 123-45-6789", fill="black", font=font)
    draw.text((50, 150), "Address: 123 Main St", fill="black", font=font)
    
    # Add some background texture
    draw.rectangle([0, 0, 800, 600], outline="gray", width=2)
    
    img_path = tmp_path / "realistic_test.png"
    img.save(img_path)
    return img_path


@pytest.fixture
def multiple_mask_regions():
    """Create multiple mask regions for testing."""
    return [
        MaskRegion(
            bbox=BoundingBox(x1=100, y1=45, x2=250, y2=75),
            replacement_text="Jane Smith",
        ),
        MaskRegion(
            bbox=BoundingBox(x1=100, y1=95, x2=300, y2=125),
            replacement_text="XXX-XX-XXXX",
        ),
        MaskRegion(
            bbox=BoundingBox(x1=150, y1=145, x2=350, y2=175),
            replacement_text="456 Oak Ave",
        ),
    ]


@pytest.mark.skipif(
    not torch.cuda.is_available() and not torch.backends.mps.is_available(),
    reason="Requires GPU (CUDA or MPS) for ML models"
)
def test_full_pipeline_with_ml_models(realistic_test_image, multiple_mask_regions, tmp_path):
    """
    Test complete masking workflow with Paint by Example and AnyText.
    
    Requirements: 1.1, 1.2, 1.3, 2.2, 2.3, 2.4
    """
    # Initialize pipeline with ML models enabled
    pipeline = PIIMaskingPipeline(
        device="auto",  # Auto-detect best device
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    # Process document
    result = pipeline.mask_document(
        image_path=realistic_test_image,
        mask_regions=multiple_mask_regions,
    )
    
    # Verify result structure
    assert result is not None
    assert result.image is not None
    assert isinstance(result.image, Image.Image)
    assert len(result.masked_regions) == 3
    assert result.degradation_characteristics is not None
    
    # Verify image dimensions preserved
    original_img = Image.open(realistic_test_image)
    assert result.image.size == original_img.size
    
    # Save result for manual inspection
    output_path = tmp_path / "masked_output.png"
    result.save(output_path)
    assert output_path.exists()
    
    # Verify degradation characteristics are reasonable
    assert 0.0 <= result.degradation_characteristics.noise_level <= 1.0
    assert result.degradation_characteristics.blur_sigma >= 0.0
    assert 1 <= result.degradation_characteristics.jpeg_quality <= 100
    
    # Clean up GPU memory
    pipeline.release_memory()


def test_full_pipeline_cpu_fallback(realistic_test_image, multiple_mask_regions):
    """
    Test complete masking workflow on CPU (no GPU required).
    
    Requirements: 1.1, 1.2, 1.3, 2.2, 2.3, 2.4
    """
    # Initialize pipeline with CPU device
    pipeline = PIIMaskingPipeline(
        device="cpu",
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    # Process document with single region (faster on CPU)
    result = pipeline.mask_document(
        image_path=realistic_test_image,
        mask_regions=[multiple_mask_regions[0]],  # Just one region for speed
    )
    
    # Verify result
    assert result is not None
    assert result.image is not None
    assert len(result.masked_regions) == 1


def test_pipeline_with_multiple_regions(realistic_test_image, multiple_mask_regions):
    """
    Test pipeline processes multiple regions correctly.
    
    Requirements: 1.1, 1.2, 1.3
    """
    pipeline = PIIMaskingPipeline(
        device="cpu",
        enable_ml_blending=False,  # Use simple blending for speed
        enable_degradation_matching=False,
    )
    
    result = pipeline.mask_document(
        image_path=realistic_test_image,
        mask_regions=multiple_mask_regions,
    )
    
    # Verify all regions were processed
    assert len(result.masked_regions) == len(multiple_mask_regions)
    
    # Verify each region matches input
    for i, region in enumerate(result.masked_regions):
        assert region.bbox == multiple_mask_regions[i].bbox
        assert region.replacement_text == multiple_mask_regions[i].replacement_text


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires CUDA GPU"
)
def test_pipeline_on_cuda(realistic_test_image, multiple_mask_regions):
    """
    Test pipeline on CUDA device.
    
    Requirements: 1.1, 1.2, 1.3
    """
    pipeline = PIIMaskingPipeline(
        device="cuda",
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    result = pipeline.mask_document(
        image_path=realistic_test_image,
        mask_regions=[multiple_mask_regions[0]],
    )
    
    assert result is not None
    assert result.image is not None
    
    # Verify device was used
    assert pipeline.config["device"] == "cuda"
    
    pipeline.release_memory()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_pipeline_on_mps(realistic_test_image, multiple_mask_regions):
    """
    Test pipeline on MPS device.
    
    Requirements: 1.1, 1.2, 1.3
    """
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    result = pipeline.mask_document(
        image_path=realistic_test_image,
        mask_regions=[multiple_mask_regions[0]],
    )
    
    assert result is not None
    assert result.image is not None
    
    # Verify device was used
    assert pipeline.config["device"] == "mps"
    
    pipeline.release_memory()


def test_pipeline_with_different_devices(realistic_test_image, multiple_mask_regions):
    """
    Test pipeline can switch between devices.
    
    Requirements: 1.1, 1.2, 1.3
    """
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    
    for device in devices:
        pipeline = PIIMaskingPipeline(
            device=device,
            enable_ml_blending=False,  # Faster for testing
            enable_degradation_matching=False,
        )
        
        result = pipeline.mask_document(
            image_path=realistic_test_image,
            mask_regions=[multiple_mask_regions[0]],
        )
        
        assert result is not None
        assert result.image is not None
        assert pipeline.config["device"] == device
        
        if device in ["cuda", "mps"]:
            pipeline.release_memory()
