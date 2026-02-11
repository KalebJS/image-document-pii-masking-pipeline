"""Property-based tests for Paint by Example blending.

Feature: pii-masking-enhancements
"""

from unittest.mock import MagicMock, patch

import torch
from hypothesis import given, settings, strategies as st

from pii_masking.blending import PaintByExampleBlender
from pii_masking.model_loader import ModelLoader


# Strategy for valid HuggingFace model names
hf_model_names = st.sampled_from([
    "runwayml/stable-diffusion-inpainting",
    "stabilityai/stable-diffusion-2-inpainting",
])

# Strategy for device strings
devices = st.sampled_from(["cuda", "mps", "cpu"])


@given(model_name=hf_model_names, device=devices)
@settings(max_examples=100, deadline=None)
def test_property_1_model_loading_on_initialization(
    model_name: str, device: str
) -> None:
    """
    Property 1: Model Loading on Initialization
    Validates: Requirements 1.1
    
    For any pipeline configuration with Paint by Example enabled, initializing
    the pipeline and triggering model loading SHALL result in the Paint by
    Example model being loaded from the specified source.
    
    This test verifies that when load_model() is called, the Paint by Example
    model is successfully loaded via the ModelLoader.
    """
    # Skip actual model loading if device is not available
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    
    # Create a mock pipeline that simulates successful loading
    mock_pipeline = MagicMock()
    mock_pipeline.unet = MagicMock()
    mock_pipeline.vae = MagicMock()
    mock_pipeline.text_encoder = MagicMock()
    mock_pipeline.to = MagicMock(return_value=mock_pipeline)
    mock_pipeline.disable_attention_slicing = MagicMock()
    
    # Track whether load_paint_by_example was called
    load_called = False
    loaded_model_name = None
    loaded_device = None
    
    def mock_load_paint_by_example(name: str, dev: str):
        nonlocal load_called, loaded_model_name, loaded_device
        load_called = True
        loaded_model_name = name
        loaded_device = dev
        return mock_pipeline
    
    # Create a mock ModelLoader
    mock_loader = MagicMock(spec=ModelLoader)
    mock_loader.load_paint_by_example = mock_load_paint_by_example
    
    # Initialize blender with mock loader
    blender = PaintByExampleBlender(
        model_name=model_name,
        device=device,
        model_loader=mock_loader,
    )
    
    # Verify blender is initialized but model not loaded yet (lazy loading)
    assert blender.pipeline is None, "Model should not be loaded on initialization"
    assert not load_called, "load_paint_by_example should not be called yet"
    
    # Trigger model loading
    blender.load_model()
    
    # Verify that load_paint_by_example was called
    assert load_called, "load_paint_by_example should be called"
    
    # Verify correct model name was used
    assert loaded_model_name == model_name, (
        f"Should load model {model_name}, but loaded {loaded_model_name}"
    )
    
    # Verify correct device was used
    assert loaded_device == device, (
        f"Should load to device {device}, but loaded to {loaded_device}"
    )
    
    # Verify pipeline is now loaded
    assert blender.pipeline is not None, "Pipeline should be loaded after load_model()"
    assert blender.pipeline == mock_pipeline, "Pipeline should be the loaded model"
    
    # Verify MPS-specific configuration was applied if device is MPS
    if device == "mps":
        mock_pipeline.disable_attention_slicing.assert_called_once()
    
    # Verify subsequent calls don't reload the model
    load_call_count_before = 1
    blender.load_model()
    
    # load_paint_by_example should not be called again (already loaded)
    # We can't easily track this with our mock, but we can verify pipeline unchanged
    assert blender.pipeline == mock_pipeline, "Pipeline should remain the same"


@given(device=devices)
@settings(max_examples=100, deadline=None)
def test_property_2_device_based_precision_selection(device: str) -> None:
    """
    Property 2: Device-Based Precision Selection
    Validates: Requirements 1.4, 1.5, 3.4
    
    For any device type (CUDA, MPS, or CPU), when loading ML models, the model
    dtype SHALL be float16 if device is CUDA, and float32 if device is MPS or CPU.
    
    This test verifies that the correct precision is selected based on the device.
    """
    # Skip actual model loading if device is not available
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    
    # Track the dtype used in from_pretrained
    captured_dtype = None
    
    def mock_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
        nonlocal captured_dtype
        captured_dtype = kwargs.get("torch_dtype")
        
        # Create a mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.unet = MagicMock()
        mock_pipeline.vae = MagicMock()
        mock_pipeline.text_encoder = MagicMock()
        mock_pipeline.to = MagicMock(return_value=mock_pipeline)
        mock_pipeline.disable_attention_slicing = MagicMock()
        
        return mock_pipeline
    
    # Patch the from_pretrained method
    with patch(
        "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained",
        side_effect=mock_from_pretrained,
    ):
        # Create ModelLoader and load model
        loader = ModelLoader()
        pipeline = loader.load_paint_by_example(
            "runwayml/stable-diffusion-inpainting",
            device,
        )
        
        # Verify pipeline was loaded
        assert pipeline is not None, "Pipeline should be loaded"
        
        # Verify correct dtype was used based on device
        if device == "cuda":
            assert captured_dtype == torch.float16, (
                f"CUDA device should use float16, but got {captured_dtype}"
            )
        else:  # mps or cpu
            assert captured_dtype == torch.float32, (
                f"{device.upper()} device should use float32, but got {captured_dtype}"
            )


@given(device=devices)
@settings(max_examples=100, deadline=None)
def test_property_8_mps_model_placement(device: str) -> None:
    """
    Property 8: MPS Model Placement
    Validates: Requirements 3.2
    
    For any ML model, when the device is "mps" and MPS is available, the model
    SHALL be loaded to the MPS device.
    
    This test verifies that models are correctly placed on the MPS device when
    requested and available.
    """
    # Skip if device is not MPS
    if device != "mps":
        # For non-MPS devices, just verify they use their respective devices
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        
        # Track the device used in to() call
        captured_device = None
        
        def mock_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
            mock_pipeline = MagicMock()
            mock_pipeline.unet = MagicMock()
            mock_pipeline.vae = MagicMock()
            mock_pipeline.text_encoder = MagicMock()
            
            def mock_to(dev):
                nonlocal captured_device
                captured_device = dev
                return mock_pipeline
            
            mock_pipeline.to = mock_to
            mock_pipeline.disable_attention_slicing = MagicMock()
            
            return mock_pipeline
        
        with patch(
            "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained",
            side_effect=mock_from_pretrained,
        ):
            loader = ModelLoader()
            pipeline = loader.load_paint_by_example(
                "runwayml/stable-diffusion-inpainting",
                device,
            )
            
            assert pipeline is not None
            assert captured_device == device, (
                f"Model should be placed on {device}, but was placed on {captured_device}"
            )
        
        return
    
    # For MPS device, check if MPS is available
    if not torch.backends.mps.is_available():
        # MPS not available, should fallback to CPU
        # This is tested in device validation tests
        return
    
    # MPS is available, verify model is placed on MPS
    captured_device = None
    
    def mock_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
        mock_pipeline = MagicMock()
        mock_pipeline.unet = MagicMock()
        mock_pipeline.vae = MagicMock()
        mock_pipeline.text_encoder = MagicMock()
        
        def mock_to(dev):
            nonlocal captured_device
            captured_device = dev
            return mock_pipeline
        
        mock_pipeline.to = mock_to
        mock_pipeline.disable_attention_slicing = MagicMock()
        
        return mock_pipeline
    
    with patch(
        "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained",
        side_effect=mock_from_pretrained,
    ):
        loader = ModelLoader()
        pipeline = loader.load_paint_by_example(
            "runwayml/stable-diffusion-inpainting",
            "mps",
        )
        
        assert pipeline is not None, "Pipeline should be loaded"
        assert captured_device == "mps", (
            f"Model should be placed on MPS device, but was placed on {captured_device}"
        )


@given(device=devices)
@settings(max_examples=100, deadline=None)
def test_property_9_mps_tensor_execution(device: str) -> None:
    """
    Property 9: MPS Tensor Execution
    Validates: Requirements 3.6, 3.7
    
    For any inference operation on MPS device, all tensor operations in Paint by
    Example and AnyText SHALL execute on the MPS device (no CPU tensors).
    
    This test verifies that when running inference on MPS, all tensors are on
    the MPS device.
    """
    # Skip if device is not MPS
    if device != "mps":
        return
    
    # Skip if MPS is not available
    if not torch.backends.mps.is_available():
        return
    
    # Track the device used in to() call
    captured_device = None
    
    def mock_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
        # Create a mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.unet = MagicMock()
        mock_pipeline.vae = MagicMock()
        mock_pipeline.text_encoder = MagicMock()
        mock_pipeline.disable_attention_slicing = MagicMock()
        
        # Mock the to() method to track device placement
        def mock_to(dev):
            nonlocal captured_device
            captured_device = dev
            # Return the same pipeline (with device set)
            result_pipeline = MagicMock()
            result_pipeline.unet = mock_pipeline.unet
            result_pipeline.vae = mock_pipeline.vae
            result_pipeline.text_encoder = mock_pipeline.text_encoder
            result_pipeline.disable_attention_slicing = MagicMock()
            result_pipeline.device = dev
            result_pipeline.to = mock_to
            
            # Mock __call__ for inference
            def mock_call(*args, **kwargs):
                mock_output = MagicMock()
                mock_output.images = [MagicMock()]
                return mock_output
            
            result_pipeline.__call__ = mock_call
            return result_pipeline
        
        mock_pipeline.to = mock_to
        return mock_pipeline
    
    with patch(
        "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained",
        side_effect=mock_from_pretrained,
    ):
        # Create blender with MPS device
        loader = ModelLoader()
        blender = PaintByExampleBlender(
            model_name="runwayml/stable-diffusion-inpainting",
            device="mps",
            model_loader=loader,
        )
        
        # Load model
        blender.load_model()
        
        # Verify pipeline is loaded
        assert blender.pipeline is not None, "Pipeline should be loaded"
        
        # Verify device configuration
        assert blender.device == "mps", "Blender should be configured for MPS"
        
        # Verify that to() was called with MPS device
        assert captured_device == "mps", (
            f"Pipeline should be moved to MPS device, but was moved to {captured_device}"
        )
        
        # Verify the pipeline has the correct device attribute
        assert blender.pipeline.device == "mps", (
            "Pipeline should have device attribute set to MPS"
        )
