"""PII masking with style-preserving inpainting."""

from pii_masking.models import BoundingBox, MaskRegion, MaskingResult, PipelineConfig
from pii_masking.pipeline import PIIMaskingPipeline

__version__ = "0.1.0"

__all__ = [
    "PIIMaskingPipeline",
    "BoundingBox",
    "MaskRegion",
    "MaskingResult",
    "PipelineConfig",
]
