"""Main PII masking pipeline orchestration."""

from pathlib import Path
from typing import Unpack

import numpy as np
import structlog
from PIL import Image

from pii_masking.blending import BlenderFactory, PaintByExampleBlender, SimpleBlender
from pii_masking.degradation import DegradationAnalyzer, DegradationSynthesizer
from pii_masking.models import (
    BoundingBox,
    MaskRegion,
    MaskingResult,
    PipelineConfig,
)
from pii_masking.text_renderer import AnyTextRenderer, TextRendererFactory

log = structlog.stdlib.get_logger()


class PIIMaskingPipeline:
    """
    Main pipeline for PII masking with style preservation.

    Pipeline stages:
    1. Analyze degradation characteristics from surrounding regions
    2. Render replacement text with style matching (AnyText)
    3. Apply degradation to rendered text
    4. Blend into original image (Paint by Example)
    """

    def __init__(self, **config: Unpack[PipelineConfig]):
        """
        Initialize PII masking pipeline.

        Args:
            **config: Pipeline configuration options
        """
        self.config: PipelineConfig = {
            "device": config.get("device", "cuda"),
            "anytext_model_path": config.get("anytext_model_path"),
            "paint_by_example_model": config.get(
                "paint_by_example_model", "runwayml/stable-diffusion-inpainting"
            ),
            "enable_degradation_matching": config.get("enable_degradation_matching", True),
            "degradation_strength": config.get("degradation_strength", 1.0),
        }

        log.info("pipeline_init", config=self.config)

        # Initialize components
        self.degradation_analyzer = DegradationAnalyzer()
        self.degradation_synthesizer = DegradationSynthesizer()

        # Text renderer (lazy loaded)
        self.text_renderer: AnyTextRenderer | None = None

        # Blender (lazy loaded)
        self.blender: PaintByExampleBlender | SimpleBlender | None = None

    def mask_document(
        self,
        image_path: str | Path,
        mask_regions: list[MaskRegion],
        use_simple_blending: bool = False,
    ) -> MaskingResult:
        """
        Mask PII in document image.

        Args:
            image_path: Path to document image
            mask_regions: List of regions to mask with replacement text
            use_simple_blending: Use simple blending instead of Paint by Example

        Returns:
            Masking result with processed image
        """
        log.info(
            "masking_document",
            image_path=str(image_path),
            num_regions=len(mask_regions),
            use_simple_blending=use_simple_blending,
        )

        # Load image
        source_image = Image.open(image_path).convert("RGB")

        # Process each region
        result_image = source_image.copy()

        for i, region in enumerate(mask_regions):
            log.info("processing_region", region_index=i, text_length=len(region.replacement_text))

            result_image = self._process_region(
                result_image, region, use_simple_blending=use_simple_blending
            )

        # Analyze final degradation characteristics
        # Use first region as representative sample
        if mask_regions:
            final_characteristics = self.degradation_analyzer.analyze_region(
                source_image, mask_regions[0].bbox
            )
        else:
            # Default characteristics if no regions
            from pii_masking.models import DegradationCharacteristics

            final_characteristics = DegradationCharacteristics(
                noise_level=0.0,
                blur_sigma=0.0,
                jpeg_quality=95,
                brightness_mean=128.0,
                contrast_std=50.0,
            )

        result = MaskingResult(
            image=result_image,
            masked_regions=mask_regions,
            degradation_characteristics=final_characteristics,
        )

        log.info("masking_complete", num_regions=len(mask_regions))

        return result

    def _process_region(
        self,
        source_image: Image.Image,
        region: MaskRegion,
        use_simple_blending: bool = False,
    ) -> Image.Image:
        """Process a single mask region."""
        # Stage 1: Analyze degradation
        if self.config["enable_degradation_matching"]:
            degradation = self.degradation_analyzer.analyze_region(source_image, region.bbox)
        else:
            # Use default characteristics
            from pii_masking.models import DegradationCharacteristics

            degradation = DegradationCharacteristics(
                noise_level=0.0,
                blur_sigma=0.0,
                jpeg_quality=95,
                brightness_mean=128.0,
                contrast_std=50.0,
            )

        # Stage 2: Render text with style
        if self.text_renderer is None:
            self.text_renderer = TextRendererFactory.create_renderer(
                renderer_type="anytext",
                device=self.config["device"],
                model_path=self.config["anytext_model_path"],
            )

        rendered_text = self.text_renderer.render_text(source_image, region)

        # Stage 3: Apply degradation to rendered text
        if self.config["enable_degradation_matching"]:
            rendered_text = self.degradation_synthesizer.apply_degradation(
                rendered_text, degradation
            )

        # Stage 4: Create mask for blending
        mask = self._create_mask(source_image.size, region.bbox)

        # Stage 5: Blend into original
        if self.blender is None:
            blender_type = "simple" if use_simple_blending else "paint_by_example"
            self.blender = BlenderFactory.create_blender(
                blender_type=blender_type,
                device=self.config["device"],
                model_name=self.config["paint_by_example_model"],
            )

        blended = self.blender.blend(
            source_image=source_image,
            rendered_text=rendered_text,
            mask=mask,
            bbox=region.bbox,
        )

        return blended

    def _create_mask(
        self, image_size: tuple[int, int], bbox: BoundingBox
    ) -> Image.Image:
        """Create binary mask for region."""
        mask = Image.new("L", image_size, 0)

        # Draw white rectangle for mask region
        from PIL import ImageDraw

        draw = ImageDraw.Draw(mask)
        draw.rectangle(bbox.to_tuple(), fill=255)

        return mask
