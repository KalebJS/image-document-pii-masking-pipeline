"""Image blending using Paint by Example and IP-Adapter."""

from typing import Any

import structlog
import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint import (
    StableDiffusionInpaintPipeline,
)
from PIL import Image

from pii_masking.exceptions import ModelInferenceError, ModelLoadError
from pii_masking.model_loader import ModelLoader
from pii_masking.models import BoundingBox

log = structlog.stdlib.get_logger()


class PaintByExampleBlender:
    """Blend rendered text using Paint by Example for seamless integration."""

    device: str
    model_name: str
    model_loader: ModelLoader
    pipeline: StableDiffusionInpaintPipeline | None

    def __init__(
        self,
        model_name: str = "runwayml/stable-diffusion-inpainting",
        device: str = "cuda",
        model_loader: ModelLoader | None = None,
    ):
        """
        Initialize Paint by Example blender.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ("cuda", "mps", or "cpu")
            model_loader: Optional ModelLoader instance for loading models
        """
        self.device = device
        self.model_name = model_name
        self.model_loader = model_loader if model_loader is not None else ModelLoader()
        self.pipeline = None

        log.info("paint_by_example_blender_init", model=model_name, device=device)

    def load_model(self) -> None:
        """
        Lazy load Paint by Example model.

        Raises:
            ModelLoadError: If model fails to load
        """
        if self.pipeline is not None:
            log.info("paint_by_example_model_already_loaded")
            return

        log.info("loading_paint_by_example_model")

        try:
            self.pipeline = self.model_loader.load_paint_by_example(
                self.model_name,
                self.device,
            )

            # MPS-specific configuration
            if self.device == "mps":
                # Disable attention slicing for better quality on MPS
                if hasattr(self.pipeline, "disable_attention_slicing"):
                    self.pipeline.disable_attention_slicing()
                    log.info("mps_attention_slicing_disabled")

            log.info("paint_by_example_model_loaded")

        except Exception as e:
            log.error("paint_by_example_load_failed", error=str(e))
            raise ModelLoadError(f"Failed to load Paint by Example model: {e}") from e

    def blend(
        self,
        source_image: Image.Image,
        rendered_text: Image.Image,
        mask: Image.Image,
        bbox: BoundingBox,
        strength: float = 0.8,
        num_inference_steps: int = 50,
    ) -> Image.Image:
        """
        Blend rendered text into source image using inpainting.

        Note: rendered_text parameter is kept for interface compatibility but not used
        as Paint by Example generates the blended result directly.

        Args:
            source_image: Original document image
            rendered_text: Rendered text to blend in (unused, kept for compatibility)
            mask: Binary mask of region to inpaint
            bbox: Bounding box of region
            strength: Blending strength (0-1)
            num_inference_steps: Number of diffusion steps

        Returns:
            Blended image

        Raises:
            ModelInferenceError: If blending fails
        """
        log.info(
            "blending_image",
            bbox_width=bbox.width,
            bbox_height=bbox.height,
            strength=strength,
            num_inference_steps=num_inference_steps,
        )

        # Lazy load model if not already loaded
        if self.pipeline is None:
            self.load_model()

        # Ensure pipeline is loaded
        if self.pipeline is None:
            raise ModelInferenceError("Pipeline failed to load")

        try:
            # Prepare prompt and negative prompt for style-aware blending
            prompt = "seamlessly blend text into document, match surrounding style and texture"
            negative_prompt = "blurry, low quality, artifacts, mismatched style"

            # Run inpainting - diffusers pipeline returns a namespace with images list
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=source_image,
                mask_image=mask,
                num_inference_steps=num_inference_steps,
                strength=strength,
            )
            
            # Extract result image from pipeline output
            result: Image.Image = output.images[0]  # type: ignore[union-attr]

            log.info("blending_complete")

            return result

        except Exception as e:
            log.error(
                "blending_failed",
                error=str(e),
                bbox_width=bbox.width,
                bbox_height=bbox.height,
            )
            raise ModelInferenceError(f"Paint by Example blending failed: {e}") from e

    def release_memory(self) -> None:
        """Release GPU memory from the model."""
        if self.pipeline is not None:
            log.info("releasing_paint_by_example_memory", device=self.device)

            # Move pipeline to CPU to free GPU memory
            if self.device in ("cuda", "mps"):
                self.pipeline = self.pipeline.to("cpu")

            # Clear CUDA cache if on CUDA
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                log.info("cuda_cache_cleared")

            # Clear MPS cache if on MPS
            if self.device == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()
                log.info("mps_cache_cleared")

            log.info("paint_by_example_memory_released")


class SimpleBlender:
    """Simple alpha blending fallback (no ML)."""

    def blend(
        self,
        source_image: Image.Image,
        rendered_text: Image.Image,
        mask: Image.Image,
        bbox: BoundingBox,
        feather_radius: int = 5,
    ) -> Image.Image:
        """
        Simple alpha blend with feathering.

        Args:
            source_image: Original document image
            rendered_text: Rendered text to blend in
            mask: Binary mask of region
            bbox: Bounding box of region
            feather_radius: Pixels to feather mask edges

        Returns:
            Blended image
        """
        import cv2
        import numpy as np

        log.info(
            "simple_blending",
            bbox_width=bbox.width,
            bbox_height=bbox.height,
            feather_radius=feather_radius,
        )

        # Convert to numpy arrays
        source_array = np.array(source_image)
        rendered_array = np.array(rendered_text)
        mask_array = np.array(mask.convert("L"))

        # Feather mask edges
        if feather_radius > 0:
            mask_array = cv2.GaussianBlur(
                mask_array, (feather_radius * 2 + 1, feather_radius * 2 + 1), 0
            )

        # Normalize mask to 0-1
        mask_normalized = mask_array.astype(float) / 255.0

        # Expand mask to 3 channels
        if len(source_array.shape) == 3:
            mask_3ch = np.stack([mask_normalized] * 3, axis=-1)
        else:
            mask_3ch = mask_normalized

        # Alpha blend
        blended = (
            rendered_array * mask_3ch + source_array * (1 - mask_3ch)
        ).astype(np.uint8)

        result = Image.fromarray(blended)

        log.info("simple_blending_complete")

        return result


class BlenderFactory:
    """Factory for creating image blenders."""

    @staticmethod
    def create_blender(
        blender_type: str = "paint_by_example",
        device: str = "cuda",
        **kwargs: Any,
    ) -> PaintByExampleBlender | SimpleBlender:
        """
        Create an image blender.

        Args:
            blender_type: Type of blender ("paint_by_example" or "simple")
            device: Device to run on
            **kwargs: Additional blender-specific arguments

        Returns:
            Blender instance
        """
        if blender_type == "paint_by_example":
            return PaintByExampleBlender(device=device, **kwargs)
        elif blender_type == "simple":
            return SimpleBlender()
        else:
            raise ValueError(f"Unknown blender type: {blender_type}")
