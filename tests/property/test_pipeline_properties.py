"""Property-based tests for PIIMaskingPipeline resource management."""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from pii_masking.models import BoundingBox, MaskRegion
from pii_masking.pipeline import PIIMaskingPipeline


# Test data generators
@st.composite
def bounding_boxes(draw):
    """Generate valid bounding boxes."""
    x1 = draw(st.integers(0, 500))
    y1 = draw(st.integers(0, 500))
    x2 = draw(st.integers(x1 + 50, x1 + 200))
    y2 = draw(st.integers(y1 + 20, y1 + 100))
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


@st.composite
def mask_regions(draw):
    """Generate valid mask regions."""
    bbox = draw(bounding_boxes())
    text = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))))
    font_size = draw(st.one_of(st.none(), st.integers(8, 72)))
    return MaskRegion(bbox=bbox, replacement_text=text, font_size=font_size)


# Feature: pii-masking-enhancements, Property 14: Model Reuse Across Regions
@given(regions=st.lists(mask_regions(), min_size=2, max_size=5))
@settings(max_examples=100, deadline=None)
def test_model_reuse_across_regions(regions):
    """
    Property 14: Model Reuse Across Regions
    
    For any document with multiple regions, processing all regions SHALL load
    each model type (Paint by Example, AnyText) at most once.
    
    Validates: Requirements 5.1
    """
    import tempfile
    
    # Create a test image in a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_image_path = Path(tmp_dir) / "test.png"
        img = Image.new("RGB", (800, 600), color="white")
        img.save(test_image_path)
        
        # Mock the model loader and factories to track calls
        with patch("pii_masking.pipeline.TextRendererFactory.create_renderer") as mock_text_factory, \
             patch("pii_masking.pipeline.BlenderFactory.create_blender") as mock_blender_factory:
            
            # Setup mocks
            mock_renderer = MagicMock()
            mock_renderer.render_text.return_value = Image.new("RGB", (800, 600), color="white")
            mock_text_factory.return_value = mock_renderer
            
            mock_blender = MagicMock()
            mock_blender.blend.return_value = Image.new("RGB", (800, 600), color="white")
            mock_blender_factory.return_value = mock_blender
            
            # Initialize pipeline
            pipeline = PIIMaskingPipeline(device="cpu", enable_ml_blending=False)
            
            # Process document with multiple regions
            _ = pipeline.mask_document(test_image_path, regions)
            
            # Verify each factory was called at most once
            assert mock_text_factory.call_count <= 1, \
                f"Text renderer factory called {mock_text_factory.call_count} times, expected at most 1"
            assert mock_blender_factory.call_count <= 1, \
                f"Blender factory called {mock_blender_factory.call_count} times, expected at most 1"



# Feature: pii-masking-enhancements, Property 15: Memory Warning on High Usage
@given(
    allocated_percent=st.floats(min_value=0.0, max_value=100.0),
    device=st.sampled_from(["cuda", "cpu"])
)
@settings(max_examples=100, deadline=None)
def test_memory_warning_on_high_usage(allocated_percent, device):
    """
    Property 15: Memory Warning on High Usage
    
    For any GPU device, when memory usage exceeds 80% of available memory,
    the pipeline SHALL log a warning.
    
    Validates: Requirements 5.3
    """
    if device == "cpu":
        # CPU doesn't have GPU memory monitoring, skip
        return
    
    # Mock torch.cuda to simulate memory usage
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.memory_allocated") as mock_allocated, \
         patch("torch.cuda.memory_reserved", return_value=0), \
         patch("torch.cuda.get_device_properties") as mock_props:
        
        # Setup memory values
        total_memory = 8 * (1024 ** 3)  # 8 GB
        allocated_memory = int(total_memory * (allocated_percent / 100))
        
        mock_allocated.return_value = allocated_memory
        mock_device_props = Mock()
        mock_device_props.total_memory = total_memory
        mock_props.return_value = mock_device_props
        
        # Initialize pipeline
        pipeline = PIIMaskingPipeline(device=device, enable_ml_blending=False)
        
        # Capture logs
        with patch("pii_masking.pipeline.log") as mock_log:
            # Call memory monitoring
            pipeline._monitor_memory_usage()
            
            # Check if warning was logged when usage > 80%
            if allocated_percent > 80:
                # Should have logged a warning
                warning_calls = [call for call in mock_log.warning.call_args_list 
                                if "high_memory_usage" in str(call)]
                assert len(warning_calls) > 0, \
                    f"Expected warning for {allocated_percent:.1f}% usage, but none logged"
            else:
                # Should not have logged a warning
                warning_calls = [call for call in mock_log.warning.call_args_list 
                                if "high_memory_usage" in str(call)]
                assert len(warning_calls) == 0, \
                    f"Unexpected warning for {allocated_percent:.1f}% usage"



# Feature: pii-masking-enhancements, Property 16: Lazy Model Loading
@given(device=st.sampled_from(["cuda", "mps", "cpu"]))
@settings(max_examples=100, deadline=None)
def test_lazy_model_loading(device):
    """
    Property 16: Lazy Model Loading
    
    For any pipeline initialization, ML models SHALL not be loaded until
    the first mask_document call that requires them.
    
    Validates: Requirements 5.4
    """
    # Mock device validation to avoid actual device checks
    with patch("pii_masking.device_manager.DeviceManager.validate_device", return_value="cpu"):
        # Mock the factories to track when models are loaded
        with patch("pii_masking.pipeline.TextRendererFactory.create_renderer") as mock_text_factory, \
             patch("pii_masking.pipeline.BlenderFactory.create_blender") as mock_blender_factory:
            
            # Initialize pipeline
            pipeline = PIIMaskingPipeline(device=device, enable_ml_blending=False)
            
            # Verify no models were loaded during initialization
            assert mock_text_factory.call_count == 0, \
                "Text renderer should not be loaded during initialization"
            assert mock_blender_factory.call_count == 0, \
                "Blender should not be loaded during initialization"
            
            # Now process a document
            import tempfile
            with tempfile.TemporaryDirectory() as tmp_dir:
                test_image_path = Path(tmp_dir) / "test.png"
                img = Image.new("RGB", (800, 600), color="white")
                img.save(test_image_path)
                
                # Setup mocks for actual processing
                mock_renderer = MagicMock()
                mock_renderer.render_text.return_value = Image.new("RGB", (800, 600), color="white")
                mock_text_factory.return_value = mock_renderer
                
                mock_blender = MagicMock()
                mock_blender.blend.return_value = Image.new("RGB", (800, 600), color="white")
                mock_blender_factory.return_value = mock_blender
                
                # Create a region
                region = MaskRegion(
                    bbox=BoundingBox(x1=10, y1=10, x2=100, y2=50),
                    replacement_text="test"
                )
                
                # Process document
                _ = pipeline.mask_document(test_image_path, [region])
                
                # Now models should be loaded
                assert mock_text_factory.call_count == 1, \
                    "Text renderer should be loaded on first mask_document call"
                assert mock_blender_factory.call_count == 1, \
                    "Blender should be loaded on first mask_document call"



# Feature: pii-masking-enhancements, Property 17: Intermediate Tensor Cleanup
@given(
    num_regions=st.integers(min_value=2, max_value=10),
    device=st.sampled_from(["cuda", "mps"])
)
@settings(max_examples=100, deadline=None)
def test_intermediate_tensor_cleanup(num_regions, device):
    """
    Property 17: Intermediate Tensor Cleanup
    
    For any region processing operation, after the region is processed,
    intermediate tensors SHALL be cleared from GPU memory (memory usage
    should not accumulate linearly with region count).
    
    Validates: Requirements 5.5
    """
    import tempfile
    
    # Create test regions
    regions = [
        MaskRegion(
            bbox=BoundingBox(x1=10 + i*100, y1=10, x2=90 + i*100, y2=50),
            replacement_text=f"test{i}"
        )
        for i in range(num_regions)
    ]
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_image_path = Path(tmp_dir) / "test.png"
        img = Image.new("RGB", (1200, 600), color="white")
        img.save(test_image_path)
        
        # Mock device validation to return the requested GPU device
        with patch("pii_masking.device_manager.DeviceManager.validate_device", return_value=device), \
             patch("pii_masking.pipeline.TextRendererFactory.create_renderer") as mock_text_factory, \
             patch("pii_masking.pipeline.BlenderFactory.create_blender") as mock_blender_factory:
            
            # Setup mocks
            mock_renderer = MagicMock()
            mock_renderer.render_text.return_value = Image.new("RGB", (1200, 600), color="white")
            mock_text_factory.return_value = mock_renderer
            
            mock_blender = MagicMock()
            mock_blender.blend.return_value = Image.new("RGB", (1200, 600), color="white")
            mock_blender_factory.return_value = mock_blender
            
            # Mock torch cleanup functions
            with patch("torch.cuda.is_available", return_value=(device == "cuda")), \
                 patch("torch.cuda.empty_cache") as mock_cuda_cache, \
                 patch("torch.cuda.memory_allocated", return_value=0), \
                 patch("torch.cuda.memory_reserved", return_value=0), \
                 patch("torch.cuda.get_device_properties") as mock_device_props, \
                 patch("torch.backends.mps.is_available", return_value=(device == "mps")), \
                 patch("torch.mps.empty_cache", create=True) as mock_mps_cache, \
                 patch("gc.collect") as mock_gc:
                
                # Setup CUDA device properties mock
                if device == "cuda":
                    mock_props = Mock()
                    mock_props.total_memory = 8 * (1024 ** 3)  # 8 GB
                    mock_device_props.return_value = mock_props
                
                # Initialize pipeline with GPU device
                pipeline = PIIMaskingPipeline(device=device, enable_ml_blending=False)
                
                # Process document with multiple regions
                _ = pipeline.mask_document(test_image_path, regions)
                
                # Verify cleanup was called after each region
                # Should be called at least once per region
                if device == "cuda":
                    assert mock_cuda_cache.call_count >= num_regions, \
                        f"CUDA cache should be cleared at least {num_regions} times, was {mock_cuda_cache.call_count}"
                elif device == "mps":
                    assert mock_mps_cache.call_count >= num_regions, \
                        f"MPS cache should be cleared at least {num_regions} times, was {mock_mps_cache.call_count}"
                
                # Garbage collection should be called
                assert mock_gc.call_count >= num_regions, \
                    f"GC should be called at least {num_regions} times, was {mock_gc.call_count}"
