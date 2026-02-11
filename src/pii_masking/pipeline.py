"""Main PII masking pipeline orchestration."""

from pathlib import Path
from typing import Unpack

import numpy as np
import structlog
from PIL import Image

from pii_masking.blending import BlenderFactory, PaintByExampleBlender, SimpleBlender
from pii_masking.degradation import DegradationAnalyzer, DegradationSynthesizer
from pii_masking.device_manager import DeviceManager
from pii_masking.model_loader import ModelLoader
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
        # Validate and setup device
        requested_device = config.get("device", "cuda")
        validated_device = DeviceManager.validate_device(requested_device)
        
        self.config: PipelineConfig = {
            "device": validated_device,
            "anytext_model_path": config.get("anytext_model_path"),
            "paint_by_example_model": config.get(
                "paint_by_example_model", "runwayml/stable-diffusion-inpainting"
            ),
            "enable_degradation_matching": config.get("enable_degradation_matching", True),
            "degradation_strength": config.get("degradation_strength", 1.0),
            "cache_dir": config.get("cache_dir"),
            "enable_ml_blending": config.get("enable_ml_blending", True),
        }

        log.info("pipeline_init", config=self.config)

        # Initialize ModelLoader with cache_dir
        self.model_loader = ModelLoader(cache_dir=self.config["cache_dir"])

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
    ) -> MaskingResult:
        """
        Mask PII in document image.

        Args:
            image_path: Path to document image
            mask_regions: List of regions to mask with replacement text

        Returns:
            Masking result with processed image
        """
        log.info(
            "masking_document",
            image_path=str(image_path),
            num_regions=len(mask_regions),
        )

        # Load image
        source_image = Image.open(image_path).convert("RGB")

        # Process each region
        result_image = source_image.copy()

        for i, region in enumerate(mask_regions):
            log.info("processing_region", region_index=i, text_length=len(region.replacement_text))

            result_image = self._process_region(result_image, region)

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
    ) -> Image.Image:
        """
        Process a single mask region.
        
        Args:
            source_image: Source document image
            region: Region to mask
            
        Returns:
            Image with masked region
        """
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

        # Stage 2: Render text with style (lazy loading)
        if self.text_renderer is None:
            self.text_renderer = TextRendererFactory.create_renderer(
                renderer_type="anytext",
                device=self.config["device"],
                model_path=self.config["anytext_model_path"],
                model_loader=self.model_loader,
            )

        rendered_text = self.text_renderer.render_text(source_image, region)

        # Stage 3: Apply degradation to rendered text
        if self.config["enable_degradation_matching"]:
            rendered_text = self.degradation_synthesizer.apply_degradation(
                rendered_text, degradation
            )

        # Stage 4: Create mask for blending
        mask = self._create_mask(source_image.size, region.bbox)

        # Stage 5: Blend into original (lazy loading)
        if self.blender is None:
            # Use ML blending if enabled, otherwise simple blending
            blender_type = "paint_by_example" if self.config["enable_ml_blending"] else "simple"
            self.blender = BlenderFactory.create_blender(
                blender_type=blender_type,
                device=self.config["device"],
                model_name=self.config["paint_by_example_model"],
                model_loader=self.model_loader,
            )

        blended = self.blender.blend(
            source_image=source_image,
            rendered_text=rendered_text,
            mask=mask,
            bbox=region.bbox,
        )

        # Stage 6: Cleanup intermediate tensors
        self._cleanup_intermediate_tensors()

        return blended

    def _cleanup_intermediate_tensors(self) -> None:
        """Clean up intermediate tensors from GPU memory after processing a region."""
        if self.config["device"] in ["cuda", "mps"]:
            import torch
            import gc
            
            # Monitor memory usage before cleanup
            self._monitor_memory_usage()
            
            # Force garbage collection
            gc.collect()
            
            # Clear CUDA cache if available
            if self.config["device"] == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Clear MPS cache if available
            elif self.config["device"] == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            
            log.debug("intermediate_tensors_cleaned", device=self.config["device"])

    def _monitor_memory_usage(self) -> None:
        """
        Monitor GPU memory usage and log warnings when exceeding 80%.
        
        Tracks memory usage for CUDA and MPS devices to help prevent OOM errors.
        """
        import torch
        
        device = self.config["device"]
        
        if device == "cuda" and torch.cuda.is_available():
            # Get CUDA memory stats
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)  # GB
            
            # Get total memory (device 0)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
            
            usage_percent = (allocated / total) * 100
            
            log.debug(
                "cuda_memory_usage",
                allocated_gb=f"{allocated:.2f}",
                reserved_gb=f"{reserved:.2f}",
                total_gb=f"{total:.2f}",
                usage_percent=f"{usage_percent:.1f}",
            )
            
            if usage_percent > 80:
                log.warning(
                    "high_memory_usage",
                    device="cuda",
                    usage_percent=f"{usage_percent:.1f}",
                    allocated_gb=f"{allocated:.2f}",
                    total_gb=f"{total:.2f}",
                )
        
        elif device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            # MPS doesn't provide detailed memory stats like CUDA
            # Log that we're monitoring but can't get precise numbers
            log.debug("mps_memory_monitoring", note="MPS does not provide detailed memory statistics")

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

    def release_memory(self) -> None:
        """
        Release GPU memory from all loaded models.
        
        This method clears GPU memory used by ML models to free up resources.
        Useful when processing multiple documents or when memory is constrained.
        """
        log.info("releasing_memory")
        
        # Release blender memory
        if self.blender is not None and hasattr(self.blender, "release_memory"):
            self.blender.release_memory()
        
        # Release text renderer memory
        if self.text_renderer is not None and hasattr(self.text_renderer, "release_memory"):
            self.text_renderer.release_memory()
        
        # Clear CUDA cache if available
        if self.config["device"] == "cuda":
            import torch
            torch.cuda.empty_cache()
            log.info("cuda_cache_cleared")
        
        log.info("memory_released")
