"""Example usage of PII masking pipeline."""

from pathlib import Path

from pii_masking import PIIMaskingPipeline
from pii_masking.models import BoundingBox, MaskRegion
from pii_masking.utils import configure_logging


def main() -> None:
    """Run example PII masking."""
    # Configure logging
    configure_logging(level="INFO")

    # Initialize pipeline
    pipeline = PIIMaskingPipeline(
        device="cpu",  # Use "cuda" if GPU available
        enable_degradation_matching=True,
        degradation_strength=1.0,
    )

    # Define regions to mask
    # Example: masking name and SSN in a contract
    mask_regions = [
        MaskRegion(
            bbox=BoundingBox(x1=100, y1=200, x2=300, y2=250),
            replacement_text="John Smith",
            font_size=24,
        ),
        MaskRegion(
            bbox=BoundingBox(x1=100, y1=300, x2=300, y2=350),
            replacement_text="555-123-4567",
            font_size=20,
        ),
    ]

    # Process document
    # Note: You'll need to provide an actual document image
    # For testing, create a simple test image:
    print("Creating test image...")
    create_test_image("test_document.png")

    print("Masking PII...")
    result = pipeline.mask_document(
        image_path="test_document.png",
        mask_regions=mask_regions,
        use_simple_blending=True,  # Use simple blending for faster testing
    )

    # Save result
    output_path = "test_document_masked.png"
    result.save(output_path)
    print(f"Masked document saved to: {output_path}")

    # Print degradation characteristics
    print("\nDegradation characteristics:")
    print(f"  Noise level: {result.degradation_characteristics.noise_level:.3f}")
    print(f"  Blur sigma: {result.degradation_characteristics.blur_sigma:.3f}")
    print(f"  JPEG quality: {result.degradation_characteristics.jpeg_quality}")


def create_test_image(output_path: str) -> None:
    """Create a simple test document image."""
    from PIL import Image, ImageDraw, ImageFont

    # Create white background
    img = Image.new("RGB", (800, 600), color="white")
    draw = ImageDraw.Draw(img)

    # Add some text to simulate a document
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font = ImageFont.load_default()

    draw.text((50, 50), "CONFIDENTIAL CONTRACT", fill="black", font=font)
    draw.text((50, 100), "Employee Name: [REDACTED]", fill="black", font=font)
    draw.text((50, 150), "This document contains sensitive information.", fill="black", font=font)
    draw.text((100, 200), "Jane Doe", fill="black", font=font)  # Will be masked
    draw.text((100, 300), "123-45-6789", fill="black", font=font)  # Will be masked

    # Add some noise to simulate scanning
    import numpy as np

    img_array = np.array(img)
    noise = np.random.normal(0, 10, img_array.shape)
    noisy = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy)

    img.save(output_path)
    print(f"Test image created: {output_path}")


if __name__ == "__main__":
    main()
