#!/usr/bin/env python3
"""Download and cache ML models for PII masking."""

import sys
from pathlib import Path

import structlog

log = structlog.stdlib.get_logger()


def download_paint_by_example() -> None:
    """Download Paint by Example model from HuggingFace."""
    log.info("downloading_paint_by_example")
    
    try:
        from diffusers import StableDiffusionInpaintPipeline
        
        model_name = "runwayml/stable-diffusion-inpainting"
        log.info("loading_model", model=model_name)
        
        # This will download and cache the model
        pipeline = StableDiffusionInpaintPipeline.from_pretrained(
            model_name,
            cache_dir=None,  # Use default HF cache
        )
        
        log.info("model_downloaded", model=model_name)
        
    except Exception as e:
        log.error("download_failed", model="paint_by_example", error=str(e))
        raise


def download_anytext() -> None:
    """Clone AnyText repository and download models."""
    log.info("downloading_anytext")
    
    try:
        import subprocess
        
        cache_dir = Path.home() / ".cache" / "anytext"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        repo_path = cache_dir / "AnyText"
        
        if repo_path.exists():
            log.info("anytext_repo_exists", path=str(repo_path))
            return
        
        log.info("cloning_anytext_repo", path=str(repo_path))
        
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/tyxsspa/AnyText.git",
                str(repo_path),
            ],
            check=True,
        )
        
        log.info("anytext_cloned", path=str(repo_path))
        
    except Exception as e:
        log.error("download_failed", model="anytext", error=str(e))
        raise


def main() -> None:
    """Download all models."""
    from pii_masking.utils import configure_logging
    
    configure_logging(level="INFO")
    
    log.info("starting_model_download")
    
    try:
        download_paint_by_example()
        download_anytext()
        
        log.info("all_models_downloaded")
        
    except Exception as e:
        log.error("model_download_failed", error=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
