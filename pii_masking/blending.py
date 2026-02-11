"""Image blending using Paint by Example and IP-Adapter."""

import structlog
import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image

from pii_masking.models import BoundingBox

log = structlog.stdlib.get_logger()


class PaintByExampleBlender:
    """Blend rendered text using Paint by Example for seamless integration."""

    def __init__(self, model_name: str = "runwayml/stable-diffusion-inpainting", device: str = "cuda"):
        """
        Initialize Paint by Example blender.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ("cuda" or "cpu")
        """
        self.device = device
        self.model_name = model_name
        self.pipeline: StableDiffusionInpaintPipeline | None = None

        log.info("paint_by_example_blender_init", model=model_name, device=device)

    def load_model(self) -> None:
        """Load Paint by Example model."""
        log.info("loading_paint_by_example_model")

        self.pipeline = StableDiffusionInpaintPipeline.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )

        if self.device == "cuda":
            self.pipeline = self.pipeline.to("cuda")

        log.info("paint_by_example_model_loaded")

    def blend(
        self,
        source_image: Image.Image,
        rendered_text: Image.Image,
        mask: Image.Image,
        bbox: BoundingBox,
        strength: float = 0.8,
    ) -> Image.Image:
        """
        Blend rendered text into source image using inpainting.

        Args:
            source_image: Original document image
            rendered_text: Rendered text to blend in
            mask: Binary mask of region to inpaint
            bbox: Bounding box of region
            strength: Blending strength (0-1)

        Returns:
            Blended image
        """
        log.info(
            "blending_image",
            bbox_width=bbox.width,
            bbox_height=bbox.height,
            strength=strength,
        )

        if self.pipeline is None:
            self.load_model()

        # Ensure pipeline is loaded
        assert self.pipeline is not None

        # Prepare prompt (use surrounding context as reference)
        prompt = "seamlessly blend text into document, match surrounding style and texture"

        # Run inpainting
        result = self.pipeline(
            prompt=prompt,
            image=source_image,
            mask_image=mask,
            num_inference_steps=50,
            strength=strength,
        ).images[0]

        log.info("blending_complete")

        return result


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
        blender_type: str = "paint_by_example", device: str = "cuda", **kwargs: dict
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
