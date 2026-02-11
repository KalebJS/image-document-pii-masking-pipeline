"""Data models for PII masking pipeline."""

from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Bounding box coordinates (x1, y1, x2, y2)."""

    x1: int = Field(ge=0, description="Left x coordinate")
    y1: int = Field(ge=0, description="Top y coordinate")
    x2: int = Field(ge=0, description="Right x coordinate")
    y2: int = Field(ge=0, description="Bottom y coordinate")

    def to_tuple(self) -> tuple[int, int, int, int]:
        """Convert to tuple format."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> int:
        """Get width of bounding box."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Get height of bounding box."""
        return self.y2 - self.y1


class MaskRegion(BaseModel):
    """Region to mask with replacement text."""

    bbox: BoundingBox
    replacement_text: str = Field(min_length=1, description="Text to replace PII with")
    font_size: int | None = Field(default=None, ge=1, description="Optional font size hint")

    model_config = {"arbitrary_types_allowed": True}


class DegradationCharacteristics(BaseModel):
    """Characteristics of document degradation."""

    noise_level: float = Field(ge=0.0, le=1.0, description="Estimated noise level")
    blur_sigma: float = Field(ge=0.0, description="Gaussian blur sigma")
    jpeg_quality: int = Field(ge=1, le=100, description="Estimated JPEG quality")
    brightness_mean: float = Field(description="Mean brightness")
    contrast_std: float = Field(ge=0.0, description="Contrast standard deviation")

    model_config = {"arbitrary_types_allowed": True}


class MaskingResult(BaseModel):
    """Result of PII masking operation."""

    image: Image.Image
    masked_regions: list[MaskRegion]
    degradation_characteristics: DegradationCharacteristics

    model_config = {"arbitrary_types_allowed": True}

    def save(self, path: str | Path) -> None:
        """Save masked image to file."""
        self.image.save(path)


class DeviceInfo(BaseModel):
    """Information about selected device."""

    device: str  # "cuda", "mps", or "cpu"
    requested_device: str  # Original request
    fallback_occurred: bool
    device_name: str | None = None  # GPU name if available


class ModelCacheInfo(BaseModel):
    """Information about cached models."""

    model_name: str
    cache_path: Path
    size_mb: float
    last_accessed: float  # Unix timestamp


class PipelineConfig(TypedDict, total=False):
    """Configuration for masking pipeline."""

    device: str  # "cuda", "mps", "cpu", or "auto"
    anytext_model_path: str | None
    paint_by_example_model: str
    enable_degradation_matching: bool
    degradation_strength: float
    cache_dir: str | None  # Custom cache directory
    enable_ml_blending: bool  # Toggle Paint by Example vs simple blending
