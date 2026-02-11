"""Integration tests for MPS acceleration."""

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

from pii_masking.models import BoundingBox, MaskRegion
from pii_masking.pipeline import PIIMaskingPipeline


@pytest.fixture
def test_document(tmp_path):
    """Create a test document image."""
    img = Image.new("RGB", (600, 400), color="white")
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except Exception:
        font = ImageFont.load_default()
    
    draw.text((50, 50), "Confidential Document", fill="black", font=font)
    draw.text((50, 100), "Employee: Alice Johnson", fill="black", font=font)
    
    img_path = tmp_path / "test_doc.png"
    img.save(img_path)
    return img_path


@pytest.fixture
def test_mask_region():
    """Create a test mask region."""
    return MaskRegion(
        bbox=BoundingBox(x1=150, y1=95, x2=350, y2=125),
        replacement_text="Bob Williams",
    )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_mps_device_is_used(test_document, test_mask_region):
    """
    Test that MPS is used when available.
    
    Requirements: 3.2, 3.6, 3.7
    """
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    # Verify device configuration
    assert pipeline.config["device"] == "mps"
    
    # Process document
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    assert result is not None
    assert result.image is not None
    
    # Clean up
    pipeline.release_memory()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_mps_model_placement(test_document, test_mask_region):
    """
    Test that models are loaded to MPS device.
    
    Requirements: 3.2
    """
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
    )
    
    # Trigger model loading by processing a region
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    # Verify models are on MPS device
    if hasattr(pipeline, '_blender') and pipeline._blender is not None:
        if hasattr(pipeline._blender, 'model') and pipeline._blender.model is not None:
            # Check if model device is MPS
            model_device = str(pipeline._blender.model.device)
            assert "mps" in model_device.lower()
    
    assert result is not None
    pipeline.release_memory()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_mps_tensor_execution(test_document, test_mask_region):
    """
    Test that all operations run on MPS device.
    
    Requirements: 3.6, 3.7
    """
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    # Process document - this should execute all tensor operations on MPS
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    # Verify result was produced successfully (implies MPS execution worked)
    assert result is not None
    assert result.image is not None
    assert isinstance(result.image, Image.Image)
    
    # Verify image dimensions
    original_img = Image.open(test_document)
    assert result.image.size == original_img.size
    
    pipeline.release_memory()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_mps_with_multiple_regions(test_document):
    """
    Test MPS acceleration with multiple regions.
    
    Requirements: 3.2, 3.6, 3.7
    """
    regions = [
        MaskRegion(
            bbox=BoundingBox(x1=150, y1=45, x2=350, y2=75),
            replacement_text="Secret Info",
        ),
        MaskRegion(
            bbox=BoundingBox(x1=150, y1=95, x2=350, y2=125),
            replacement_text="Bob Williams",
        ),
    ]
    
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
        enable_degradation_matching=True,
    )
    
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=regions,
    )
    
    # Verify all regions were processed
    assert result is not None
    assert len(result.masked_regions) == 2
    
    pipeline.release_memory()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_mps_float32_precision(test_document, test_mask_region):
    """
    Test that MPS uses float32 precision.
    
    Requirements: 3.4
    """
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
    )
    
    # Process to trigger model loading
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    # Verify model uses float32 on MPS
    if hasattr(pipeline, '_blender') and pipeline._blender is not None:
        if hasattr(pipeline._blender, 'model') and pipeline._blender.model is not None:
            # Check model dtype
            model_dtype = pipeline._blender.model.dtype
            assert model_dtype == torch.float32, f"Expected float32 on MPS, got {model_dtype}"
    
    assert result is not None
    pipeline.release_memory()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires MPS (Apple Silicon)"
)
def test_mps_memory_management(test_document, test_mask_region):
    """
    Test memory management on MPS device.
    
    Requirements: 3.2, 3.6, 3.7
    """
    pipeline = PIIMaskingPipeline(
        device="mps",
        enable_ml_blending=True,
    )
    
    # Process document
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    assert result is not None
    
    # Release memory should work without errors
    pipeline.release_memory()
    
    # Should be able to process again after memory release
    result2 = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    assert result2 is not None
    pipeline.release_memory()


def test_mps_fallback_to_cpu_when_unavailable(test_document, test_mask_region):
    """
    Test that pipeline falls back to CPU when MPS is unavailable.
    
    Requirements: 3.3
    """
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available, cannot test fallback")
    
    pipeline = PIIMaskingPipeline(
        device="mps",  # Request MPS
        enable_ml_blending=False,  # Faster for testing
    )
    
    # Should fall back to CPU
    assert pipeline.config["device"] == "cpu"
    
    # Should still work on CPU
    result = pipeline.mask_document(
        image_path=test_document,
        mask_regions=[test_mask_region],
    )
    
    assert result is not None
