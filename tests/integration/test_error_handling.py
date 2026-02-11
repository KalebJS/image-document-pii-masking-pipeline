"""Integration tests for error handling."""

import pytest
import torch
from pathlib import Path
from unittest.mock import patch, MagicMock
from PIL import Image, ImageDraw

from pii_masking.exceptions import (
    ModelLoadError,
    ModelInferenceError,
    RenderError,
    DeviceUnavailableError,
)
from pii_masking.models import BoundingBox, MaskRegion
from pii_masking.pipeline import PIIMaskingPipeline


@pytest.fixture
def test_image(tmp_path):
    """Create a test image."""
    img = Image.new("RGB", (400, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "Test Document", fill="black")
    
    img_path = tmp_path / "test.png"
    img.save(img_path)
    return img_path


@pytest.fixture
def test_mask_region():
    """Create a test mask region."""
    return MaskRegion(
        bbox=BoundingBox(x1=50, y1=45, x2=200, y2=75),
        replacement_text="Masked Text",
    )


def test_invalid_device_raises_error():
    """
    Test that invalid device raises clear error.
    
    Requirements: All error handling requirements
    """
    with pytest.raises((ValueError, DeviceUnavailableError)):
        pipeline = PIIMaskingPipeline(device="invalid_device")


def test_nonexistent_image_raises_error(test_mask_region):
    """
    Test that nonexistent image path raises clear error.
    
    Requirements: All error handling requirements
    """
    pipeline = PIIMaskingPipeline(device="cpu")
    
    with pytest.raises((FileNotFoundError, OSError)):
        pipeline.mask_document(
            image_path="nonexistent_file.png",
            mask_regions=[test_mask_region],
        )


def test_invalid_mask_region_raises_error(test_image):
    """
    Test that invalid mask region raises clear error.
    
    Requirements: All error handling requirements
    """
    pipeline = PIIMaskingPipeline(device="cpu")
    
    # Invalid bounding box (x2 < x1)
    invalid_region = MaskRegion(
        bbox=BoundingBox(x1=200, y1=50, x2=50, y2=100),
        replacement_text="Test",
    )
    
    # Should raise validation error or produce invalid result
    with pytest.raises((ValueError, Exception)):
        pipeline.mask_document(
            image_path=test_image,
            mask_regions=[invalid_region],
        )


def test_model_load_failure_raises_clear_error(test_image, test_mask_region):
    """
    Test that model loading failure raises clear error.
    
    Requirements: All error handling requirements
    """
    # Mock model loader to simulate failure
    with patch('pii_masking.model_loader.ModelLoader.load_anytext') as mock_anytext:
        mock_anytext.side_effect = ModelLoadError("Failed to load AnyText model")
        
        pipeline = PIIMaskingPipeline(
            device="cpu",
            enable_ml_blending=True,
        )
        
        with pytest.raises((ModelLoadError, RenderError)) as exc_info:
            pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )
        
        assert "Failed to load" in str(exc_info.value)


def test_model_inference_failure_raises_clear_error(test_image, test_mask_region):
    """
    Test that model inference failure raises clear error.
    
    Requirements: All error handling requirements
    """
    # Mock AnyText render to succeed but blender to fail
    with patch('pii_masking.text_renderer.AnyTextModel.render') as mock_render, \
         patch('pii_masking.blending.PaintByExampleBlender.blend') as mock_blend:
        
        # Mock AnyText render to return a valid image
        mock_render.return_value = Image.new("RGB", (400, 300), color="white")
        
        # Mock blender to simulate inference failure
        mock_blend.side_effect = ModelInferenceError("Inference failed")
        
        pipeline = PIIMaskingPipeline(
            device="cpu",
            enable_ml_blending=True,
        )
        
        with pytest.raises(ModelInferenceError) as exc_info:
            pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )
        
        assert "Inference failed" in str(exc_info.value)


def test_render_failure_raises_clear_error(test_image, test_mask_region):
    """
    Test that text rendering failure raises clear error.
    
    Requirements: All error handling requirements
    """
    # Mock renderer to simulate failure
    with patch('pii_masking.text_renderer.AnyTextRenderer.render_text') as mock_render:
        mock_render.side_effect = RenderError("Rendering failed")
        
        pipeline = PIIMaskingPipeline(
            device="cpu",
            enable_ml_blending=False,
        )
        
        with pytest.raises(RenderError) as exc_info:
            pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )
        
        assert "Rendering failed" in str(exc_info.value)


def test_no_fallback_on_ml_model_failure(test_image, test_mask_region):
    """
    Test that there are no silent fallbacks when ML models fail.
    
    Requirements: All error handling requirements
    """
    # Mock AnyText loader to fail
    with patch('pii_masking.model_loader.ModelLoader.load_anytext') as mock_anytext:
        mock_anytext.side_effect = ModelLoadError("AnyText model not found")
        
        pipeline = PIIMaskingPipeline(
            device="cpu",
            enable_ml_blending=True,
        )
        
        # Should raise error, not fall back silently
        with pytest.raises((ModelLoadError, RenderError)):
            pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )


def test_no_fallback_on_anytext_failure(test_image, test_mask_region):
    """
    Test that there are no silent fallbacks when AnyText fails.
    
    Requirements: All error handling requirements
    """
    # Mock AnyText to fail
    with patch('pii_masking.text_renderer.AnyTextModel.render') as mock_render:
        mock_render.side_effect = RenderError("AnyText failed")
        
        pipeline = PIIMaskingPipeline(
            device="cpu",
            enable_ml_blending=False,
        )
        
        # Should raise error, not fall back to PIL
        with pytest.raises(RenderError):
            pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )


def test_cuda_unavailable_fallback_with_warning(test_image, test_mask_region):
    """
    Test that CUDA unavailable triggers fallback with warning.
    
    Requirements: 3.5
    """
    if torch.cuda.is_available():
        pytest.skip("CUDA is available, cannot test fallback")
    
    # Mock AnyText to avoid needing actual model
    with patch('pii_masking.model_loader.ModelLoader.load_anytext') as mock_anytext:
        mock_anytext.return_value = MagicMock()
        
        # Request CUDA when it's not available
        pipeline = PIIMaskingPipeline(
            device="cuda",
            enable_ml_blending=False,
        )
        
        # Should fall back to CPU
        assert pipeline.config["device"] == "cpu"
        
        # Mock the render to avoid actual model execution
        with patch('pii_masking.text_renderer.AnyTextModel.render') as mock_render:
            mock_render.return_value = Image.new("RGB", (400, 300), color="white")
            
            # Should still work
            result = pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )
            
            assert result is not None


def test_mps_unavailable_fallback_with_warning(test_image, test_mask_region):
    """
    Test that MPS unavailable triggers fallback with warning.
    
    Requirements: 3.3
    """
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available, cannot test fallback")
    
    # Mock AnyText to avoid needing actual model
    with patch('pii_masking.model_loader.ModelLoader.load_anytext') as mock_anytext:
        mock_anytext.return_value = MagicMock()
        
        # Request MPS when it's not available
        pipeline = PIIMaskingPipeline(
            device="mps",
            enable_ml_blending=False,
        )
        
        # Should fall back to CPU
        assert pipeline.config["device"] == "cpu"
        
        # Mock the render to avoid actual model execution
        with patch('pii_masking.text_renderer.AnyTextModel.render') as mock_render:
            mock_render.return_value = Image.new("RGB", (400, 300), color="white")
            
            # Should still work
            result = pipeline.mask_document(
                image_path=test_image,
                mask_regions=[test_mask_region],
            )
    
    assert result is not None


def test_empty_mask_regions_list(test_image):
    """
    Test that empty mask regions list is handled gracefully.
    
    Requirements: All error handling requirements
    """
    pipeline = PIIMaskingPipeline(device="cpu")
    
    # Empty list should either return original image or raise clear error
    result = pipeline.mask_document(
        image_path=test_image,
        mask_regions=[],
    )
    
    # Should return something (original image)
    assert result is not None
    assert result.image is not None


def test_out_of_bounds_mask_region(test_image):
    """
    Test that out-of-bounds mask region is handled.
    
    Requirements: All error handling requirements
    """
    pipeline = PIIMaskingPipeline(device="cpu")
    
    # Region outside image bounds
    out_of_bounds_region = MaskRegion(
        bbox=BoundingBox(x1=500, y1=500, x2=600, y2=600),
        replacement_text="Test",
    )
    
    # Should either clip or raise clear error
    try:
        result = pipeline.mask_document(
            image_path=test_image,
            mask_regions=[out_of_bounds_region],
        )
        # If it succeeds, verify result exists
        assert result is not None
    except (ValueError, IndexError) as e:
        # If it fails, error should be clear
        assert len(str(e)) > 0


def test_corrupted_image_raises_error(tmp_path, test_mask_region):
    """
    Test that corrupted image raises clear error.
    
    Requirements: All error handling requirements
    """
    # Create a corrupted image file
    corrupted_path = tmp_path / "corrupted.png"
    corrupted_path.write_bytes(b"not an image")
    
    pipeline = PIIMaskingPipeline(device="cpu")
    
    with pytest.raises((OSError, Exception)):
        pipeline.mask_document(
            image_path=corrupted_path,
            mask_regions=[test_mask_region],
        )


def test_error_messages_are_actionable(test_image, test_mask_region):
    """
    Test that error messages provide actionable information.
    
    Requirements: All error handling requirements
    """
    # Mock AnyText and blender to simulate CUDA OOM error
    with patch('pii_masking.model_loader.ModelLoader.load_anytext') as mock_anytext, \
         patch('pii_masking.blending.PaintByExampleBlender.blend') as mock_blend:
        
        mock_anytext.return_value = MagicMock()
        mock_blend.side_effect = RuntimeError("CUDA out of memory")
        
        pipeline = PIIMaskingPipeline(
            device="cpu",
            enable_ml_blending=True,
        )
        
        # Mock render to get past AnyText
        with patch('pii_masking.text_renderer.AnyTextModel.render') as mock_render:
            mock_render.return_value = Image.new("RGB", (400, 300), color="white")
            
            with pytest.raises(RuntimeError) as exc_info:
                pipeline.mask_document(
                    image_path=test_image,
                    mask_regions=[test_mask_region],
                )
            
            # Error message should mention the issue
            error_msg = str(exc_info.value)
        assert "memory" in error_msg.lower() or "CUDA" in error_msg
