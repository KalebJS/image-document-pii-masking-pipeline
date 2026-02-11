"""Unit tests for ModelLoader class."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pii_masking.exceptions import ModelLoadError, NetworkError
from pii_masking.model_loader import ModelLoader


class TestModelLoader:
    """Unit tests for ModelLoader class."""

    def test_paint_by_example_uses_hf_cache(self):
        """
        Test that Paint by Example models use HuggingFace cache.
        
        Requirements: 4.3
        """
        loader = ModelLoader()
        
        # Mock the StableDiffusionInpaintPipeline.from_pretrained method
        with patch(
            "pii_masking.model_loader.StableDiffusionInpaintPipeline.from_pretrained"
        ) as mock_from_pretrained:
            # Create a mock pipeline
            mock_pipeline = MagicMock()
            mock_pipeline.to.return_value = mock_pipeline
            mock_from_pretrained.return_value = mock_pipeline
            
            # Mock the validation method
            with patch.object(loader, "_validate_pipeline", return_value=True):
                # Load the model
                model_name = "runwayml/stable-diffusion-inpainting"
                loader.load_paint_by_example(model_name, "cpu")
                
                # Verify from_pretrained was called (which uses HF cache automatically)
                mock_from_pretrained.assert_called_once()
                
                # Verify the call includes the model name
                call_args = mock_from_pretrained.call_args
                assert call_args[0][0] == model_name
                
                # Verify no custom cache_dir was passed (uses HF default cache)
                # HuggingFace's from_pretrained uses the default HF cache when
                # cache_dir is not specified
                assert "cache_dir" not in call_args[1]

    def test_custom_cache_directory_configuration(self, tmp_path):
        """
        Test that ModelLoader accepts and uses custom cache_dir parameter.
        
        Requirements: 4.6
        """
        # Create a custom cache directory
        custom_cache = tmp_path / "custom_cache"
        
        # Initialize ModelLoader with custom cache_dir
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        # Verify the cache_dir was set correctly
        assert loader.cache_dir == custom_cache
        
        # Verify the directory was created
        assert custom_cache.exists()
        assert custom_cache.is_dir()
        
        # Test that AnyText repo would be cloned to custom location
        expected_repo_path = custom_cache / "anytext"
        
        # Mock the git clone to avoid actual network call
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            
            repo_path = loader.setup_anytext_repo()
            
            # Verify the repo path is under custom cache directory
            assert repo_path == expected_repo_path
            assert str(custom_cache) in str(repo_path)

    def test_anytext_repo_setup(self, tmp_path):
        """
        Test that AnyText repository is cloned to correct location.
        
        Requirements: 2.1
        """
        # Create a custom cache directory for testing
        custom_cache = tmp_path / "test_cache"
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        expected_repo_path = custom_cache / "anytext"
        
        # Mock the git clone subprocess call
        with patch("subprocess.run") as mock_run:
            # Simulate successful git clone
            mock_run.return_value = MagicMock(returncode=0, stderr="")
            
            # Call setup_anytext_repo
            repo_path = loader.setup_anytext_repo()
            
            # Verify the repo path is correct
            assert repo_path == expected_repo_path
            
            # Verify git clone was called with correct arguments
            mock_run.assert_called_once()
            call_args = mock_run.call_args[0][0]
            assert call_args[0] == "git"
            assert call_args[1] == "clone"
            assert call_args[2] == "https://github.com/tyxsspa/AnyText.git"
            assert call_args[3] == str(expected_repo_path)

    def test_anytext_repo_required_files_exist(self, tmp_path):
        """
        Test that required files exist after AnyText repository setup.
        
        Requirements: 2.1
        """
        # Create a custom cache directory for testing
        custom_cache = tmp_path / "test_cache"
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        expected_repo_path = custom_cache / "anytext"
        
        # Create the repo directory structure to simulate successful clone
        expected_repo_path.mkdir(parents=True)
        (expected_repo_path / ".git").mkdir()
        
        # Mock the git clone subprocess call
        with patch("subprocess.run") as mock_run:
            # Simulate successful git clone
            mock_run.return_value = MagicMock(returncode=0, stderr="")
            
            # Call setup_anytext_repo
            repo_path = loader.setup_anytext_repo()
            
            # Verify the repo path exists
            assert repo_path.exists()
            assert repo_path.is_dir()
            
            # Verify .git directory exists (indicates successful clone)
            assert (repo_path / ".git").exists()
            assert (repo_path / ".git").is_dir()

    def test_anytext_repo_already_exists(self, tmp_path):
        """
        Test that setup_anytext_repo returns existing repo without re-cloning.
        
        Requirements: 2.1
        """
        # Create a custom cache directory for testing
        custom_cache = tmp_path / "test_cache"
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        expected_repo_path = custom_cache / "anytext"
        
        # Create the repo directory structure to simulate existing clone
        expected_repo_path.mkdir(parents=True)
        (expected_repo_path / ".git").mkdir()
        
        # Mock the git clone subprocess call
        with patch("subprocess.run") as mock_run:
            # Call setup_anytext_repo
            repo_path = loader.setup_anytext_repo()
            
            # Verify the repo path is correct
            assert repo_path == expected_repo_path
            
            # Verify git clone was NOT called (repo already exists)
            mock_run.assert_not_called()

    def test_anytext_repo_clone_retry_on_failure(self, tmp_path):
        """
        Test that setup_anytext_repo retries on clone failure.
        
        Requirements: 2.1
        """
        # Create a custom cache directory for testing
        custom_cache = tmp_path / "test_cache"
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        # Mock the git clone subprocess call to fail twice then succeed
        with patch("subprocess.run") as mock_run:
            with patch("time.sleep"):  # Mock sleep to speed up test
                # First two calls fail, third succeeds
                mock_run.side_effect = [
                    MagicMock(
                        returncode=1,
                        stderr="Network error",
                        **{"__bool__": lambda self: False}
                    ),
                    MagicMock(
                        returncode=1,
                        stderr="Network error",
                        **{"__bool__": lambda self: False}
                    ),
                    MagicMock(returncode=0, stderr=""),
                ]
                
                # Make the first two calls raise CalledProcessError
                def side_effect_func(*args, **kwargs):
                    if mock_run.call_count <= 2:
                        raise subprocess.CalledProcessError(
                            1, "git", stderr="Network error"
                        )
                    return MagicMock(returncode=0, stderr="")
                
                mock_run.side_effect = side_effect_func
                
                # Call setup_anytext_repo
                repo_path = loader.setup_anytext_repo()
                
                # Verify the repo path is correct
                assert repo_path == custom_cache / "anytext"
                
                # Verify git clone was called 3 times (2 failures + 1 success)
                assert mock_run.call_count == 3

    def test_anytext_repo_clone_fails_after_retries(self, tmp_path):
        """
        Test that setup_anytext_repo raises NetworkError after max retries.
        
        Requirements: 2.1
        """
        # Create a custom cache directory for testing
        custom_cache = tmp_path / "test_cache"
        loader = ModelLoader(cache_dir=str(custom_cache))
        
        # Mock the git clone subprocess call to always fail
        with patch("subprocess.run") as mock_run:
            with patch("time.sleep"):  # Mock sleep to speed up test
                # Make all calls raise CalledProcessError
                mock_run.side_effect = subprocess.CalledProcessError(
                    1, "git", stderr="Network error"
                )
                
                # Call setup_anytext_repo and expect NetworkError
                with pytest.raises(NetworkError) as exc_info:
                    loader.setup_anytext_repo()
                
                # Verify the error message mentions retries
                assert "after 3 attempts" in str(exc_info.value)
                
                # Verify git clone was called 3 times (max retries)
                assert mock_run.call_count == 3
