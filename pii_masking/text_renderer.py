"""Text rendering with style preservation using AnyText."""

from pathlib import Path

import structlog
import torch
from PIL import Image

from pii_masking.models import BoundingBox, MaskRegion

log = structlog.stdlib.get_logger()


class AnyTextRenderer:
    """
    Text renderer using AnyText for style-aware generation.

    Note: This is a placeholder implementation. Full AnyText integration
    requires cloning the AnyText repository and setting up their models.
    """

    def __init__(self, model_path: str | None = None, device: str = "cuda"):
        """
        Initialize AnyText renderer.

        Args:
            model_path: Path to AnyText checkpoint (optional)
            device: Device to run on ("cuda" or "cpu")
        """
        self.device = device
        self.model_path = model_path
        self.model = None

        log.info("anytext_renderer_init", device=device, model_path=model_path)

    def load_model(self) -> None:
        """Load AnyText model (placeholder for actual implementation)."""
        log.info("loading_anytext_model")

        # TODO: Implement actual AnyText model loading
        # This requires:
        # 1. Clone https://github.com/tyxsspa/AnyText
        # 2. Download model weights
        # 3. Import and initialize their pipeline

        log.warning(
            "anytext_not_implemented",
            message="Using fallback text renderer. Clone AnyText for full functionality.",
        )

    def render_text(
        self,
        source_image: Image.Image,
        mask_region: MaskRegion,
        prompt: str | None = None,
    ) -> Image.Image:
        """
        Render replacement text with style matching.

        Args:
            source_image: Original document image for style reference
            mask_region: Region to render text in
            prompt: Optional prompt for style guidance

        Returns:
            Rendered text image (same size as source)
        """
        log.info(
            "rendering_text",
            text_length=len(mask_region.replacement_text),
            bbox_width=mask_region.bbox.width,
            bbox_height=mask_region.bbox.height,
        )

        # TODO: Implement actual AnyText rendering
        # For now, use fallback simple text rendering
        return self._fallback_render(source_image, mask_region)

    def _fallback_render(
        self, source_image: Image.Image, mask_region: MaskRegion
    ) -> Image.Image:
        """
        Fallback text renderer using PIL (simple, no style matching).

        This is a placeholder until AnyText is integrated.
        """
        from PIL import ImageDraw, ImageFont

        log.info("using_fallback_renderer")

        # Create a copy of the source image
        result = source_image.copy()
        draw = ImageDraw.Draw(result)

        # Calculate font size based on bbox height
        font_size = mask_region.font_size or int(mask_region.bbox.height * 0.7)

        try:
            # Try to use a default font
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except Exception:
            # Fallback to default PIL font
            font = ImageFont.load_default()
            log.warning("using_default_font", reason="Could not load system font")

        # Get text bounding box
        text_bbox = draw.textbbox((0, 0), mask_region.replacement_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        # Center text in bbox
        x = mask_region.bbox.x1 + (mask_region.bbox.width - text_width) // 2
        y = mask_region.bbox.y1 + (mask_region.bbox.height - text_height) // 2

        # Draw white background
        draw.rectangle(mask_region.bbox.to_tuple(), fill="white")

        # Draw text
        draw.text((x, y), mask_region.replacement_text, fill="black", font=font)

        log.info("fallback_render_complete")

        return result


class TextRendererFactory:
    """Factory for creating text renderers."""

    @staticmethod
    def create_renderer(
        renderer_type: str = "anytext", device: str = "cuda", **kwargs: dict
    ) -> AnyTextRenderer:
        """
        Create a text renderer.

        Args:
            renderer_type: Type of renderer ("anytext" or "fallback")
            device: Device to run on
            **kwargs: Additional renderer-specific arguments

        Returns:
            Text renderer instance
        """
        if renderer_type == "anytext":
            return AnyTextRenderer(device=device, **kwargs)
        else:
            raise ValueError(f"Unknown renderer type: {renderer_type}")
