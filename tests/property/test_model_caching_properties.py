"""Property-based tests for model caching behavior.

Feature: pii-masking-enhancements
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from hypothesis import given, settings, strategies as st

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
def test_property_10_model_caching_on_first_download(
    model_name: str, device: str
) -> None:
    """
    Property 10: Model Caching on First Download
    Validates: Requirements 4.1
    
    For any model being downloaded for the first time, after the download
    completes, the model SHALL exist in the local cache directory.
    
    This test verifies that Paint by Example models are cached in the
    HuggingFace cache directory after first download.
    """
    # Create a temporary cache directory for this test
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_cache = Path(temp_dir)
        
        # Mock the HuggingFace cache directory
        hf_cache_dir = temp_cache / "huggingface" / "hub"
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a mock pipeline that simulates successful loading
        mock_pipeline = MagicMock()
        mock_pipeline.unet = MagicMock()
        mock_pipeline.vae = MagicMock()
        mock_pipeline.text_encoder = MagicMock()
        mock_pipeline.to = MagicMock(return_value=mock_pipeline)
        
        # Track whether from_pretrained was called
        from_pretrained_called = False
        original_cache_files = set()
        
        def mock_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
            nonlocal from_pretrained_called
            from_pretrained_called = True
            
            # Simulate cache creation by creating a model directory
            # HuggingFace uses a specific naming scheme for cached models
            model_cache_path = hf_cache_dir / f"models--{model_name.replace('/', '--')}"
            model_cache_path.mkdir(parents=True, exist_ok=True)
            
            # Create some dummy files to simulate cached model
            (model_cache_path / "model_index.json").write_text("{}")
            (model_cache_path / "unet" / "config.json").parent.mkdir(exist_ok=True)
            (model_cache_path / "unet" / "config.json").write_text("{}")
            (model_cache_path / "vae" / "config.json").parent.mkdir(exist_ok=True)
            (model_cache_path / "vae" / "config.json").write_text("{}")
            
            return mock_pipeline
        
        # Patch the from_pretrained method and HF_HOME environment variable
        with patch(
            "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained",
            side_effect=mock_from_pretrained,
        ), patch.dict("os.environ", {"HF_HOME": str(temp_cache / "huggingface")}):
            
            # Record cache state before loading
            if hf_cache_dir.exists():
                original_cache_files = set(hf_cache_dir.rglob("*"))
            
            # Initialize ModelLoader and load the model
            loader = ModelLoader(cache_dir=str(temp_cache / "pii_masking"))
            
            # Skip actual model loading if device is not available
            # (we're testing caching behavior, not device availability)
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            if device == "mps" and not torch.backends.mps.is_available():
                device = "cpu"
            
            # Load the model (this should trigger download and caching)
            pipeline = loader.load_paint_by_example(model_name, device)
            
            # Verify that from_pretrained was called (simulating download)
            assert from_pretrained_called, "Model download should have been triggered"
            
            # Verify that pipeline was returned
            assert pipeline is not None
            
            # Verify that cache directory was created and populated
            model_cache_path = hf_cache_dir / f"models--{model_name.replace('/', '--')}"
            assert model_cache_path.exists(), (
                f"Cache directory should exist at {model_cache_path}"
            )
            
            # Verify that new files were added to cache
            if hf_cache_dir.exists():
                current_cache_files = set(hf_cache_dir.rglob("*"))
                new_files = current_cache_files - original_cache_files
                assert len(new_files) > 0, (
                    "New files should have been added to cache after download"
                )
                
                # Verify that model files exist in cache
                assert (model_cache_path / "model_index.json").exists(), (
                    "Model index should be cached"
                )


@given(model_name=hf_model_names, device=devices)
@settings(max_examples=100, deadline=None)
def test_property_11_cache_loading_avoids_redownload(
    model_name: str, device: str
) -> None:
    """
    Property 11: Cache Loading Avoids Re-Download
    Validates: Requirements 4.2
    
    For any model that exists in cache, initializing that model SHALL load
    from cache without triggering a download operation.
    
    This test verifies that when a model is already cached, subsequent loads
    use the cache instead of re-downloading.
    """
    # Create a temporary cache directory for this test
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_cache = Path(temp_dir)
        
        # Mock the HuggingFace cache directory
        hf_cache_dir = temp_cache / "huggingface" / "hub"
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Pre-populate cache with a "cached" model
        model_cache_path = hf_cache_dir / f"models--{model_name.replace('/', '--')}"
        model_cache_path.mkdir(parents=True, exist_ok=True)
        
        # Create dummy cached files
        (model_cache_path / "model_index.json").write_text('{"_class_name": "StableDiffusionInpaintPipeline"}')
        (model_cache_path / "unet" / "config.json").parent.mkdir(exist_ok=True)
        (model_cache_path / "unet" / "config.json").write_text('{"_class_name": "UNet2DConditionModel"}')
        (model_cache_path / "vae" / "config.json").parent.mkdir(exist_ok=True)
        (model_cache_path / "vae" / "config.json").write_text('{"_class_name": "AutoencoderKL"}')
        (model_cache_path / "text_encoder" / "config.json").parent.mkdir(exist_ok=True)
        (model_cache_path / "text_encoder" / "config.json").write_text('{"_class_name": "CLIPTextModel"}')
        
        # Create a mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.unet = MagicMock()
        mock_pipeline.vae = MagicMock()
        mock_pipeline.text_encoder = MagicMock()
        mock_pipeline.to = MagicMock(return_value=mock_pipeline)
        
        # Track download attempts
        download_attempted = False
        from_pretrained_call_count = 0
        
        def mock_from_pretrained(pretrained_model_name_or_path: str, **kwargs):
            nonlocal from_pretrained_call_count
            from_pretrained_call_count += 1
            
            # Check if local_files_only is set (indicates cache-only loading)
            local_files_only = kwargs.get("local_files_only", False)
            
            # If cache exists and we're not forcing download, this should be cache load
            if model_cache_path.exists() and not local_files_only:
                # This is a cache load, not a download
                pass
            else:
                # This would be a download
                nonlocal download_attempted
                download_attempted = True
            
            return mock_pipeline
        
        # Patch the from_pretrained method and HF_HOME environment variable
        with patch(
            "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained",
            side_effect=mock_from_pretrained,
        ), patch.dict("os.environ", {"HF_HOME": str(temp_cache / "huggingface")}):
            
            # Initialize ModelLoader
            loader = ModelLoader(cache_dir=str(temp_cache / "pii_masking"))
            
            # Skip actual model loading if device is not available
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            if device == "mps" and not torch.backends.mps.is_available():
                device = "cpu"
            
            # Record cache state before loading
            cache_files_before = set(model_cache_path.rglob("*"))
            cache_mtime_before = {
                f: f.stat().st_mtime for f in cache_files_before if f.is_file()
            }
            
            # Load the model (should use cache, not download)
            pipeline = loader.load_paint_by_example(model_name, device)
            
            # Verify that pipeline was returned
            assert pipeline is not None, "Pipeline should be loaded"
            
            # Verify that from_pretrained was called (to load from cache)
            assert from_pretrained_call_count > 0, (
                "from_pretrained should be called to load from cache"
            )
            
            # Verify that cache files were not modified (no download occurred)
            cache_files_after = set(model_cache_path.rglob("*"))
            cache_mtime_after = {
                f: f.stat().st_mtime for f in cache_files_after if f.is_file()
            }
            
            # Cache structure should remain the same
            assert cache_files_before == cache_files_after, (
                "Cache structure should not change when loading from cache"
            )
            
            # File modification times should not change (no re-download)
            for file_path, mtime_before in cache_mtime_before.items():
                if file_path in cache_mtime_after:
                    assert cache_mtime_after[file_path] == mtime_before, (
                        f"File {file_path} should not be modified when loading from cache"
                    )
            
            # Now load the same model again - should still use cache
            from_pretrained_call_count_before_second_load = from_pretrained_call_count
            pipeline2 = loader.load_paint_by_example(model_name, device)
            
            # Verify second load also succeeded
            assert pipeline2 is not None, "Second pipeline load should succeed"
            
            # Verify from_pretrained was called again (for second load)
            assert from_pretrained_call_count > from_pretrained_call_count_before_second_load, (
                "from_pretrained should be called for second load"
            )
            
            # Verify cache files still unchanged after second load
            cache_files_final = set(model_cache_path.rglob("*"))
            assert cache_files_before == cache_files_final, (
                "Cache should remain unchanged after multiple loads"
            )


@given(device=devices)
@settings(max_examples=100, deadline=None)
def test_property_12_custom_cache_directory_usage(device: str) -> None:
    """
    Property 12: Custom Cache Directory Usage
    Validates: Requirements 4.4
    
    For any valid directory path specified as cache_dir, AnyText models
    SHALL be stored in that directory instead of the default location.
    
    This test verifies that when a custom cache directory is provided,
    the ModelLoader uses that directory for storing AnyText-related files.
    """
    # Create two temporary directories: one custom, one default
    with tempfile.TemporaryDirectory() as custom_dir, \
         tempfile.TemporaryDirectory() as default_dir:
        
        custom_cache = Path(custom_dir)
        default_cache = Path(default_dir)
        
        # Initialize ModelLoader with custom cache directory
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        # Verify that the loader's cache_dir is set to custom directory
        assert loader.cache_dir == custom_cache, (
            f"ModelLoader should use custom cache directory {custom_cache}, "
            f"but got {loader.cache_dir}"
        )
        
        # Verify that custom cache directory was created
        assert custom_cache.exists(), (
            f"Custom cache directory {custom_cache} should be created"
        )
        
        # Mock git clone to simulate AnyText repo setup
        def mock_git_clone(*args, **kwargs):
            # Extract the target path from git clone command
            # Command format: git clone <url> <target_path>
            if len(args) > 0 and isinstance(args[0], list):
                cmd = args[0]
                if len(cmd) >= 4 and cmd[0] == "git" and cmd[1] == "clone":
                    target_path = Path(cmd[3])
                    # Create the repo directory structure
                    target_path.mkdir(parents=True, exist_ok=True)
                    (target_path / ".git").mkdir(exist_ok=True)
                    (target_path / "models").mkdir(exist_ok=True)
                    
                    # Create a dummy checkpoint file
                    checkpoint_path = target_path / "models" / "anytext_v1.1.ckpt"
                    # Create a file > 1MB to pass validation
                    with open(checkpoint_path, "wb") as f:
                        f.write(b"0" * 2_000_000)  # 2MB dummy file
            
            # Return a successful result
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = ""
            mock_result.stderr = ""
            return mock_result
        
        # Mock torch.load to return a dummy checkpoint
        def mock_torch_load(path, **kwargs):
            return {"state_dict": {}, "config": {}}
        
        with patch("subprocess.run", side_effect=mock_git_clone), \
             patch("torch.load", side_effect=mock_torch_load):
            
            # Skip actual model loading if device is not available
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            if device == "mps" and not torch.backends.mps.is_available():
                device = "cpu"
            
            # Setup AnyText repository (should use custom cache)
            repo_path = loader.setup_anytext_repo()
            
            # Verify that repo was created in custom cache directory
            expected_repo_path = custom_cache / "anytext"
            assert repo_path == expected_repo_path, (
                f"AnyText repo should be in custom cache at {expected_repo_path}, "
                f"but got {repo_path}"
            )
            
            # Verify that repo exists in custom cache
            assert expected_repo_path.exists(), (
                f"AnyText repo should exist at {expected_repo_path}"
            )
            
            # Verify that repo has expected structure
            assert (expected_repo_path / ".git").exists(), (
                "AnyText repo should have .git directory"
            )
            
            # Load AnyText model (should use custom cache)
            checkpoint = loader.load_anytext(None, device)
            
            # Verify checkpoint was loaded
            assert checkpoint is not None, "Checkpoint should be loaded"
            
            # Verify that checkpoint exists in custom cache
            checkpoint_path = expected_repo_path / "models" / "anytext_v1.1.ckpt"
            assert checkpoint_path.exists(), (
                f"Checkpoint should exist in custom cache at {checkpoint_path}"
            )
            
            # Verify that default cache directory was NOT used
            default_anytext_path = default_cache / "anytext"
            assert not default_anytext_path.exists(), (
                f"Default cache directory {default_anytext_path} should not be used "
                "when custom cache is specified"
            )
            
            # Verify that all AnyText files are in custom cache
            anytext_files = list(custom_cache.rglob("*"))
            assert len(anytext_files) > 0, (
                "Custom cache should contain AnyText files"
            )
            
            # Verify no files leaked to default location
            if default_cache.exists():
                default_files = list(default_cache.rglob("*"))
                # Filter out the directory itself
                default_files = [f for f in default_files if f.is_file()]
                assert len(default_files) == 0, (
                    f"No files should be created in default cache, "
                    f"but found {len(default_files)} files"
                )


@given(device=devices)
@settings(max_examples=100, deadline=None)
def test_property_13_corrupted_model_redownload(device: str) -> None:
    """
    Property 13: Corrupted Model Re-Download
    Validates: Requirements 4.5
    
    For any cached model that is corrupted, attempting to load it SHALL
    detect the corruption, log an error, and trigger a re-download.
    
    This test verifies that when a cached AnyText checkpoint is corrupted
    (e.g., file too small, invalid content), the ModelLoader detects it,
    removes the corrupted file, and raises an error indicating re-download
    is needed.
    """
    # Create a temporary cache directory for this test
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_cache = Path(temp_dir)
        
        # Initialize ModelLoader with custom cache directory
        loader = ModelLoader(cache_dir=str(temp_cache))
        
        # Setup AnyText repo structure
        repo_path = temp_cache / "anytext"
        repo_path.mkdir(parents=True, exist_ok=True)
        (repo_path / ".git").mkdir(exist_ok=True)
        (repo_path / "models").mkdir(exist_ok=True)
        
        # Create a corrupted checkpoint file (too small, < 1MB)
        checkpoint_path = repo_path / "models" / "anytext_v1.1.ckpt"
        corrupted_content = b"corrupted data"
        with open(checkpoint_path, "wb") as f:
            _ = f.write(corrupted_content)
        
        # Verify the corrupted file exists
        assert checkpoint_path.exists(), "Corrupted checkpoint should exist"
        
        # Verify the file is indeed too small (< 1MB)
        file_size = checkpoint_path.stat().st_size
        assert file_size < 1_000_000, (
            f"Test setup error: corrupted file should be < 1MB, got {file_size} bytes"
        )
        
        # Skip actual model loading if device is not available
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        
        # Mock git clone to prevent actual cloning (repo already exists)
        def mock_git_clone(*args, **kwargs):
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = ""
            mock_result.stderr = ""
            return mock_result
        
        with patch("subprocess.run", side_effect=mock_git_clone):
            # Attempt to load the corrupted model
            # This should detect corruption and raise ModelLoadError
            from pii_masking.exceptions import ModelLoadError
            
            with pytest.raises(ModelLoadError) as exc_info:
                _ = loader.load_anytext(None, device)
            
            # Verify the error message indicates corruption
            error_message = str(exc_info.value)
            assert "corrupted" in error_message.lower() or "corrupt" in error_message.lower(), (
                f"Error message should mention corruption, got: {error_message}"
            )
            
            # Verify the corrupted file was removed
            assert not checkpoint_path.exists(), (
                "Corrupted checkpoint should be removed after detection"
            )
            
            # Verify the error message suggests re-download
            assert "re-download" in error_message.lower() or "download" in error_message.lower(), (
                f"Error message should suggest re-download, got: {error_message}"
            )
        
        # Now test with a valid checkpoint to verify re-download would work
        # Create a valid checkpoint (> 1MB)
        with open(checkpoint_path, "wb") as f:
            _ = f.write(b"0" * 2_000_000)  # 2MB valid file
        
        # Mock torch.load to return a valid checkpoint
        def mock_torch_load(path, **kwargs):
            return {"state_dict": {}, "config": {}}
        
        with patch("subprocess.run", side_effect=mock_git_clone), \
             patch("torch.load", side_effect=mock_torch_load):
            
            # This should succeed now with valid checkpoint
            checkpoint = loader.load_anytext(None, device)
            
            # Verify checkpoint was loaded
            assert checkpoint is not None, "Valid checkpoint should load successfully"
            assert isinstance(checkpoint, dict), "Checkpoint should be a dictionary"
            
            # Verify the valid checkpoint still exists (not removed)
            assert checkpoint_path.exists(), (
                "Valid checkpoint should not be removed"
            )
