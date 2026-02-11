"""Text rendering with style preservation using AnyText."""

import structlog
from PIL import Image

from pii_masking.exceptions import ModelLoadError, RenderError
from pii_masking.model_loader import ModelLoader
from pii_masking.models import BoundingBox, MaskRegion

log = structlog.stdlib.get_logger()


class AnyTextModel:
    """Wrapper for AnyText model."""

    model_path: str | None
    device: str
    model_loader: ModelLoader
    checkpoint: dict[str, object] | None
    _loaded: bool

    def __init__(self, model_path: str | None, device: str, model_loader: ModelLoader):
        """
        Initialize AnyText model.

        Args:
            model_path: Path to checkpoint
            device: Target device ("cuda", "mps", or "cpu")
            model_loader: ModelLoader instance for loading the model

        Raises:
            ModelLoadError: If model fails to load
        """
        self.model_path = model_path
        self.device = device
        self.model_loader = model_loader
        self.checkpoint = None
        self._loaded = False

        log.info("anytext_model_init", model_path=model_path, device=device)

    def _ensure_loaded(self) -> None:
        """Ensure model is loaded (lazy loading)."""
        if not self._loaded:
            try:
                self.checkpoint = self.model_loader.load_anytext(
                    self.model_path, self.device
                )
                self._loaded = True
                log.info("anytext_model_loaded")
            except Exception as e:
                log.error("anytext_model_load_failed", error=str(e))
                raise ModelLoadError(f"Failed to load AnyText model: {e}") from e

    def _extract_style_from_region(
        self, source_image: Image.Image, bbox: BoundingBox, padding: int = 20
    ) -> Image.Image:
        """
        Extract surrounding region for style reference.

        Args:
            source_image: Source document image
            bbox: Bounding box of text region
            padding: Padding around bbox for context

        Returns:
            Cropped region with padding
        """
        # Calculate padded region
        x1 = max(0, bbox.x1 - padding)
        y1 = max(0, bbox.y1 - padding)
        x2 = min(source_image.width, bbox.x2 + padding)
        y2 = min(source_image.height, bbox.y2 + padding)

        # Crop region
        style_region = source_image.crop((x1, y1, x2, y2))

        log.info(
            "style_region_extracted",
            bbox_width=bbox.width,
            bbox_height=bbox.height,
            region_width=style_region.width,
            region_height=style_region.height,
        )

        return style_region

    def _infer_font_size(self, bbox: BoundingBox) -> int:
        """
        Infer appropriate font size from bounding box dimensions.

        Args:
            bbox: Bounding box dimensions

        Returns:
            Inferred font size (typically 0.6-0.8 of bbox height)
        """
        # Use 70% of bbox height as font size
        font_size = int(bbox.height * 0.7)

        # Clamp to reasonable range
        font_size = max(8, min(font_size, 200))

        log.info("font_size_inferred", bbox_height=bbox.height, font_size=font_size)

        return font_size

    def render(
        self,
        source_image: Image.Image,
        text: str,
        bbox: BoundingBox,
        font_size: int | None = None,
    ) -> Image.Image:
        """
        Render text with style matching.

        Args:
            source_image: Source document for style reference
            text: Text to render
            bbox: Bounding box for text placement
            font_size: Optional font size hint

        Returns:
            Rendered image (full size, not just bbox)

        Raises:
            RenderError: If rendering fails
        """
        try:
            self._ensure_loaded()

            # Extract style from surrounding region
            _ = self._extract_style_from_region(source_image, bbox)

            # Infer font size if not provided
            if font_size is None:
                font_size = self._infer_font_size(bbox)

            log.info(
                "rendering_with_anytext",
                text_length=len(text),
                font_size=font_size,
                bbox_width=bbox.width,
                bbox_height=bbox.height,
            )

            # TODO: Implement actual AnyText inference
            # This requires integrating with the AnyText pipeline:
            # 1. Prepare input in AnyText format (image + text + position)
            # 2. Run inference with style matching
            # 3. Return rendered result
            #
            # For now, raise an error indicating full integration is needed
            raise RenderError(
                "AnyText inference not yet implemented. "
                + "Full integration requires setting up the AnyText pipeline "
                + "with proper model initialization and inference logic."
            )

        except RenderError:
            raise
        except Exception as e:
            log.error("anytext_render_failed", error=str(e), text_length=len(text))
            raise RenderError(f"Failed to render text with AnyText: {e}") from e


class AnyTextRenderer:
    """
    Text renderer using AnyText for style-aware generation.
    
    Uses lazy loading - model is only loaded when first needed.
    """

    device: str
    model_path: str | None
    model_loader: ModelLoader
    model: AnyTextModel | None

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        model_loader: ModelLoader | None = None,
    ):
        """
        Initialize AnyText renderer.

        Args:
            model_path: Path to AnyText checkpoint (optional)
            device: Device to run on ("cuda", "mps", or "cpu")
            model_loader: Optional ModelLoader instance (creates new one if None)
        """
        self.device = device
        self.model_path = model_path
        self.model_loader = model_loader or ModelLoader()
        self.model = None

        log.info("anytext_renderer_init", device=device, model_path=model_path)

    def load_model(self) -> None:
        """
        Lazy load AnyText model.
        
        Raises:
            ModelLoadError: If model fails to load
        """
        if self.model is not None:
            log.info("anytext_model_already_loaded")
            return

        log.info("loading_anytext_model")

        try:
            self.model = AnyTextModel(
                self.model_path, self.device, self.model_loader
            )
            log.info("anytext_model_initialized")
        except Exception as e:
            log.error("anytext_model_init_failed", error=str(e))
            raise ModelLoadError(f"Failed to initialize AnyText model: {e}") from e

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
            prompt: Optional prompt for style guidance (currently unused)

        Returns:
            Rendered text image (same size as source)
            
        Raises:
            ModelLoadError: If model fails to load
            RenderError: If text rendering fails
        """
        _ = prompt  # Currently unused, reserved for future use
        
        log.info(
            "rendering_text",
            text_length=len(mask_region.replacement_text),
            bbox_width=mask_region.bbox.width,
            bbox_height=mask_region.bbox.height,
        )

        # Lazy load model on first use
        if self.model is None:
            self.load_model()

        # Use AnyTextModel to render (no fallback)
        try:
            assert self.model is not None  # Type narrowing for mypy
            rendered_image = self.model.render(
                source_image=source_image,
                text=mask_region.replacement_text,
                bbox=mask_region.bbox,
                font_size=mask_region.font_size,
            )
            
            log.info("text_rendering_complete")
            return rendered_image
            
        except RenderError:
            # Re-raise RenderError as-is
            raise
        except Exception as e:
            log.error("render_text_failed", error=str(e))
            raise RenderError(f"Failed to render text: {e}") from e


class TextRendererFactory:
    """Factory for creating text renderers."""

    @staticmethod
    def create_renderer(
        renderer_type: str = "anytext",
        device: str = "cuda",
        model_loader: ModelLoader | None = None,
        model_path: str | None = None,
    ) -> AnyTextRenderer:
        """
        Create a text renderer.

        Args:
            renderer_type: Type of renderer ("anytext")
            device: Device to run on
            model_loader: Optional ModelLoader instance
            model_path: Optional path to model checkpoint

        Returns:
            Text renderer instance
            
        Raises:
            ValueError: If unknown renderer type
        """
        if renderer_type == "anytext":
            return AnyTextRenderer(
                device=device, model_loader=model_loader, model_path=model_path
            )
        else:
            raise ValueError(f"Unknown renderer type: {renderer_type}")


