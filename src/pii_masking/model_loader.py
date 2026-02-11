"""Model loader for managing ML model downloads and caching."""

import hashlib
import subprocess
import time
from pathlib import Path

import structlog
import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint import (
    StableDiffusionInpaintPipeline,
)

from pii_masking.exceptions import ModelLoadError, NetworkError

log = structlog.stdlib.get_logger()


class ModelLoader:
    """Loads and caches ML models."""

    cache_dir: Path

    def __init__(self, cache_dir: str | None = None):
        """
        Initialize model loader.

        Args:
            cache_dir: Optional custom cache directory for AnyText models.
                      Paint by Example uses HuggingFace cache automatically.
        """
        if cache_dir is None:
            self.cache_dir = Path.home() / ".cache" / "pii_masking"
        else:
            self.cache_dir = Path(cache_dir)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        log.info("model_loader_initialized", cache_dir=str(self.cache_dir))

    def setup_anytext_repo(self) -> Path:
        """
        Clone and setup AnyText repository.

        Returns:
            Path to AnyText repository

        Raises:
            NetworkError: If cloning fails after retries
            ModelLoadError: If repository setup fails
        """
        repo_path = self.cache_dir / "anytext"

        # Check if repo already exists
        if repo_path.exists() and (repo_path / ".git").exists():
            log.info("anytext_repo_exists", path=str(repo_path))
            return repo_path

        log.info("cloning_anytext_repo", path=str(repo_path))

        # Clone with retry logic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                _ = subprocess.run(
                    [
                        "git",
                        "clone",
                        "https://github.com/tyxsspa/AnyText.git",
                        str(repo_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                log.info("anytext_repo_cloned", path=str(repo_path))
                return repo_path

            except subprocess.CalledProcessError as e:
                stderr_msg = str(e.stderr) if e.stderr else "Unknown error"
                if attempt == max_retries - 1:
                    log.error(
                        "anytext_clone_failed",
                        attempt=attempt + 1,
                        error=stderr_msg,
                    )
                    raise NetworkError(
                        f"Failed to clone AnyText repository after {max_retries} attempts: {stderr_msg}"
                    ) from e

                wait_time = 2**attempt
                log.warning(
                    "anytext_clone_retry",
                    attempt=attempt + 1,
                    wait_time=wait_time,
                )
                time.sleep(wait_time)

        raise ModelLoadError("Unexpected error in setup_anytext_repo")

    def load_paint_by_example(
        self,
        model_name: str,
        device: str,
    ) -> StableDiffusionInpaintPipeline:
        """
        Load Paint by Example model with retry logic and caching.

        Args:
            model_name: HuggingFace model identifier
            device: Target device ("cuda", "mps", or "cpu")

        Returns:
            Loaded pipeline

        Raises:
            NetworkError: If download fails after retries
            ModelLoadError: If model loading fails
        """
        log.info("loading_paint_by_example", model=model_name, device=device)

        # Determine dtype based on device
        if device == "cuda":
            dtype = torch.float16
        else:
            dtype = torch.float32

        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Load model from HuggingFace (uses HF cache automatically)
                pipeline = StableDiffusionInpaintPipeline.from_pretrained(
                    model_name,
                    torch_dtype=dtype,
                    safety_checker=None,  # Disable safety checker for performance
                )

                # Move to device
                pipeline = pipeline.to(device)

                # Validate model loaded correctly
                if not self._validate_pipeline(pipeline):
                    raise ModelLoadError(f"Model validation failed for {model_name}")

                log.info(
                    "paint_by_example_loaded",
                    model=model_name,
                    device=device,
                    dtype=str(dtype),
                )
                return pipeline

            except OSError as e:
                # Network or file system error
                if attempt == max_retries - 1:
                    log.error(
                        "paint_by_example_load_failed",
                        model=model_name,
                        attempt=attempt + 1,
                        error=str(e),
                    )
                    raise NetworkError(
                        f"Failed to download {model_name} after {max_retries} attempts: {e}"
                    ) from e

                wait_time = 2**attempt
                log.warning(
                    "paint_by_example_retry",
                    model=model_name,
                    attempt=attempt + 1,
                    wait_time=wait_time,
                )
                time.sleep(wait_time)

            except Exception as e:
                log.error(
                    "paint_by_example_unexpected_error",
                    model=model_name,
                    error=str(e),
                )
                raise ModelLoadError(f"Failed to load {model_name}: {e}") from e

        raise ModelLoadError("Unexpected error in load_paint_by_example")

    def load_anytext(
        self,
        model_path: str | None,
        device: str,
    ) -> dict[str, object]:
        """
        Load AnyText model with caching support.

        Args:
            model_path: Path to AnyText checkpoint (if None, uses default)
            device: Target device ("cuda", "mps", or "cpu")

        Returns:
            Loaded AnyText checkpoint dictionary

        Raises:
            ModelLoadError: If model loading fails
            NetworkError: If repository setup fails
        """
        log.info("loading_anytext", model_path=model_path, device=device)

        # Setup repository first
        repo_path = self.setup_anytext_repo()

        # Determine checkpoint path
        if model_path is None:
            checkpoint_path = repo_path / "models" / "anytext_v1.1.ckpt"
        else:
            checkpoint_path = Path(model_path)

        # Check if checkpoint exists
        if not checkpoint_path.exists():
            log.error("anytext_checkpoint_missing", path=str(checkpoint_path))
            raise ModelLoadError(
                f"AnyText checkpoint not found at {checkpoint_path}. "
                "Please download the checkpoint from the AnyText repository."
            )

        # Validate checkpoint integrity
        if not self._validate_checkpoint(checkpoint_path):
            log.warning("anytext_checkpoint_corrupted", path=str(checkpoint_path))
            # Remove corrupted file
            checkpoint_path.unlink(missing_ok=True)
            raise ModelLoadError(
                f"Corrupted checkpoint at {checkpoint_path}. "
                "Please re-download the checkpoint."
            )

        try:
            # Load checkpoint
            checkpoint: dict[str, object] = torch.load(
                checkpoint_path, map_location=device, weights_only=False
            )

            log.info(
                "anytext_loaded",
                checkpoint_path=str(checkpoint_path),
                device=device,
            )

            # Return checkpoint (actual model wrapper will be created by AnyTextModel)
            return checkpoint

        except Exception as e:
            log.error("anytext_load_failed", error=str(e))
            raise ModelLoadError(f"Failed to load AnyText model: {e}") from e

    def _validate_pipeline(self, pipeline: StableDiffusionInpaintPipeline) -> bool:
        """
        Validate that pipeline loaded correctly.

        Args:
            pipeline: Pipeline to validate

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check that essential components exist
            return (
                hasattr(pipeline, "unet")
                and hasattr(pipeline, "vae")
                and hasattr(pipeline, "text_encoder")
                and pipeline.unet is not None
                and pipeline.vae is not None
                and pipeline.text_encoder is not None
            )
        except Exception as e:
            log.error("pipeline_validation_error", error=str(e))
            return False

    def _validate_checkpoint(self, checkpoint_path: Path) -> bool:
        """
        Validate checkpoint file integrity.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check file size (should be > 1MB for a valid checkpoint)
            file_size = checkpoint_path.stat().st_size
            if file_size < 1_000_000:  # Less than 1MB
                log.warning(
                    "checkpoint_too_small",
                    path=str(checkpoint_path),
                    size_mb=file_size / 1_000_000,
                )
                return False

            # Try to compute checksum (basic integrity check)
            try:
                with open(checkpoint_path, "rb") as f:
                    # Read first 1MB for quick validation
                    chunk = f.read(1_000_000)
                    _ = hashlib.md5(chunk).hexdigest()
                return True
            except Exception as e:
                log.error("checkpoint_checksum_failed", error=str(e))
                return False

        except Exception as e:
            log.error("checkpoint_validation_error", error=str(e))
            return False
