"""Degradation analysis and synthesis for document images."""

import cv2
import numpy as np
import structlog
from PIL import Image

from pii_masking.models import BoundingBox, DegradationCharacteristics

log = structlog.stdlib.get_logger()


class DegradationAnalyzer:
    """Analyze degradation characteristics from document regions."""

    def analyze_region(
        self, image: Image.Image, bbox: BoundingBox, context_margin: int = 20
    ) -> DegradationCharacteristics:
        """
        Analyze degradation in region surrounding the bounding box.

        Args:
            image: Source document image
            bbox: Bounding box of region to analyze around
            context_margin: Pixels to expand bbox for context analysis

        Returns:
            Degradation characteristics
        """
        log.info(
            "analyzing_degradation",
            bbox_width=bbox.width,
            bbox_height=bbox.height,
            context_margin=context_margin,
        )

        # Convert to numpy array
        img_array = np.array(image)

        # Expand bbox for context
        x1 = max(0, bbox.x1 - context_margin)
        y1 = max(0, bbox.y1 - context_margin)
        x2 = min(img_array.shape[1], bbox.x2 + context_margin)
        y2 = min(img_array.shape[0], bbox.y2 + context_margin)

        # Check if region is valid
        if x2 <= x1 or y2 <= y1:
            log.error(
                "invalid_bbox_region",
                bbox={"x1": bbox.x1, "y1": bbox.y1, "x2": bbox.x2, "y2": bbox.y2},
                image_size={"width": img_array.shape[1], "height": img_array.shape[0]},
            )
            raise ValueError(
                f"Bounding box ({bbox.x1}, {bbox.y1}, {bbox.x2}, {bbox.y2}) is out of bounds "
                f"for image of size ({img_array.shape[1]}, {img_array.shape[0]})"
            )

        # Extract context region
        context_region = img_array[y1:y2, x1:x2]

        # Additional check for empty region
        if context_region.size == 0:
            log.error("empty_context_region", bbox=bbox)
            raise ValueError(f"Context region is empty for bbox {bbox}")

        # Analyze noise
        noise_level = self._estimate_noise(context_region)

        # Analyze blur
        blur_sigma = self._estimate_blur(context_region)

        # Estimate JPEG quality
        jpeg_quality = self._estimate_jpeg_quality(context_region)

        # Analyze brightness and contrast
        brightness_mean = float(np.mean(context_region))
        contrast_std = float(np.std(context_region))

        characteristics = DegradationCharacteristics(
            noise_level=noise_level,
            blur_sigma=blur_sigma,
            jpeg_quality=jpeg_quality,
            brightness_mean=brightness_mean,
            contrast_std=contrast_std,
        )

        log.info(
            "degradation_analyzed",
            noise_level=noise_level,
            blur_sigma=blur_sigma,
            jpeg_quality=jpeg_quality,
        )

        return characteristics

    def _estimate_noise(self, region: np.ndarray) -> float:
        """Estimate noise level using Laplacian variance method."""
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
        else:
            gray = region

        # Compute Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()

        # Normalize to 0-1 range (empirical scaling)
        noise_level = min(1.0, variance / 1000.0)

        return float(noise_level)

    def _estimate_blur(self, region: np.ndarray) -> float:
        """Estimate blur using variance of Laplacian."""
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
        else:
            gray = region

        # Compute Laplacian variance (lower = more blur)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Convert to blur sigma estimate (empirical)
        if laplacian_var < 100:
            blur_sigma = 2.0
        elif laplacian_var < 500:
            blur_sigma = 1.0
        else:
            blur_sigma = 0.5

        return float(blur_sigma)

    def _estimate_jpeg_quality(self, region: np.ndarray) -> int:
        """Estimate JPEG quality from blocking artifacts."""
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
        else:
            gray = region

        # Compute gradient magnitude
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(gx**2 + gy**2)

        # Higher gradient variance suggests less compression
        gradient_var = gradient_mag.var()

        # Empirical mapping to JPEG quality
        if gradient_var > 1000:
            quality = 95
        elif gradient_var > 500:
            quality = 85
        elif gradient_var > 200:
            quality = 75
        else:
            quality = 60

        return quality


class DegradationSynthesizer:
    """Apply degradation to clean rendered text."""

    def apply_degradation(
        self, clean_image: Image.Image, characteristics: DegradationCharacteristics
    ) -> Image.Image:
        """
        Apply degradation characteristics to clean image.

        Args:
            clean_image: Clean rendered text image
            characteristics: Degradation to apply

        Returns:
            Degraded image matching characteristics
        """
        log.info(
            "applying_degradation",
            noise_level=characteristics.noise_level,
            blur_sigma=characteristics.blur_sigma,
            jpeg_quality=characteristics.jpeg_quality,
        )

        img_array = np.array(clean_image)

        # Apply blur
        if characteristics.blur_sigma > 0.1:
            img_array = self._apply_blur(img_array, characteristics.blur_sigma)

        # Apply noise
        if characteristics.noise_level > 0.01:
            img_array = self._apply_noise(img_array, characteristics.noise_level)

        # Apply JPEG compression artifacts
        img_array = self._apply_jpeg_artifacts(img_array, characteristics.jpeg_quality)

        # Adjust brightness and contrast
        img_array = self._adjust_brightness_contrast(
            img_array, characteristics.brightness_mean, characteristics.contrast_std
        )

        degraded_image = Image.fromarray(img_array.astype(np.uint8))

        log.info("degradation_applied")

        return degraded_image

    def _apply_blur(self, img: np.ndarray, sigma: float) -> np.ndarray:
        """Apply Gaussian blur."""
        kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

    def _apply_noise(self, img: np.ndarray, noise_level: float) -> np.ndarray:
        """Apply Gaussian noise."""
        noise = np.random.normal(0, noise_level * 25, img.shape)
        noisy = img + noise
        return np.clip(noisy, 0, 255)

    def _apply_jpeg_artifacts(self, img: np.ndarray, quality: int) -> np.ndarray:
        """Simulate JPEG compression artifacts."""
        # Convert to PIL, save as JPEG in memory, reload
        pil_img = Image.fromarray(img.astype(np.uint8))

        import io

        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        compressed = Image.open(buffer)

        return np.array(compressed)

    def _adjust_brightness_contrast(
        self, img: np.ndarray, target_mean: float, target_std: float
    ) -> np.ndarray:
        """Adjust brightness and contrast to match target."""
        current_mean = np.mean(img)
        current_std = np.std(img)

        # Avoid division by zero
        if current_std < 1e-6:
            return img

        # Normalize and rescale
        normalized = (img - current_mean) / current_std
        adjusted = normalized * target_std + target_mean

        return np.clip(adjusted, 0, 255)
