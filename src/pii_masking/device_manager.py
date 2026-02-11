"""Device management utilities for ML model execution."""

import structlog
import torch

from pii_masking.exceptions import DeviceUnavailableError

log = structlog.stdlib.get_logger()


class DeviceManager:
    """Manages device selection and validation for ML models."""

    @staticmethod
    def is_mps_available() -> bool:
        """
        Check if MPS is available on this system.

        Returns:
            True if MPS is available, False otherwise
        """
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    @staticmethod
    def is_cuda_available() -> bool:
        """
        Check if CUDA is available on this system.

        Returns:
            True if CUDA is available, False otherwise
        """
        return torch.cuda.is_available()

    @staticmethod
    def detect_best_device() -> str:
        """
        Auto-detect best available device.

        Priority: CUDA > MPS > CPU

        Returns:
            Device string: "cuda", "mps", or "cpu"
        """
        if DeviceManager.is_cuda_available():
            log.info("device_detected", device="cuda")
            return "cuda"
        elif DeviceManager.is_mps_available():
            log.info("device_detected", device="mps")
            return "mps"
        else:
            log.info("device_detected", device="cpu")
            return "cpu"

    @staticmethod
    def validate_device(device: str) -> str:
        """
        Validate requested device and fallback if unavailable.

        Args:
            device: Requested device ("cuda", "mps", "cpu", or "auto")

        Returns:
            Validated device string (may differ from input if fallback occurred)

        Raises:
            DeviceUnavailableError: If device string is invalid
        """
        # Handle auto detection
        if device == "auto":
            return DeviceManager.detect_best_device()

        # Validate device string
        valid_devices = ["cuda", "mps", "cpu"]
        if device not in valid_devices:
            log.error("invalid_device", device=device, valid_devices=valid_devices)
            raise DeviceUnavailableError(
                f"Invalid device '{device}'. Must be one of: {', '.join(valid_devices)}"
            )

        # Check CUDA availability
        if device == "cuda":
            if not DeviceManager.is_cuda_available():
                log.warning("cuda_unavailable_fallback", fallback="cpu")
                return "cpu"
            return "cuda"

        # Check MPS availability
        if device == "mps":
            if not DeviceManager.is_mps_available():
                log.warning("mps_unavailable_fallback", fallback="cpu")
                return "cpu"
            return "mps"

        # CPU is always available
        return "cpu"
