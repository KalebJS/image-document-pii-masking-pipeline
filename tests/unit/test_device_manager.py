"""Unit tests for device detection utility."""

from unittest.mock import patch

import pytest

from pii_masking.device_manager import DeviceManager
from pii_masking.exceptions import DeviceUnavailableError


class TestDeviceManager:
    """Unit tests for DeviceManager class."""

    def test_mps_fallback_when_unavailable(self):
        """Test that MPS falls back to CPU when unavailable."""
        with patch.object(DeviceManager, "is_mps_available", return_value=False):
            device = DeviceManager.validate_device("mps")
            assert device == "cpu"

    def test_cuda_fallback_when_unavailable(self):
        """Test that CUDA falls back to CPU when unavailable."""
        with patch.object(DeviceManager, "is_cuda_available", return_value=False):
            device = DeviceManager.validate_device("cuda")
            assert device == "cpu"

    def test_automatic_device_selection_priority_cuda_available(self):
        """Test that CUDA is selected when available (highest priority)."""
        with (
            patch.object(DeviceManager, "is_cuda_available", return_value=True),
            patch.object(DeviceManager, "is_mps_available", return_value=True),
        ):
            device = DeviceManager.detect_best_device()
            assert device == "cuda"

    def test_automatic_device_selection_priority_mps_available(self):
        """Test that MPS is selected when CUDA unavailable but MPS available."""
        with (
            patch.object(DeviceManager, "is_cuda_available", return_value=False),
            patch.object(DeviceManager, "is_mps_available", return_value=True),
        ):
            device = DeviceManager.detect_best_device()
            assert device == "mps"

    def test_automatic_device_selection_priority_cpu_fallback(self):
        """Test that CPU is selected when neither CUDA nor MPS available."""
        with (
            patch.object(DeviceManager, "is_cuda_available", return_value=False),
            patch.object(DeviceManager, "is_mps_available", return_value=False),
        ):
            device = DeviceManager.detect_best_device()
            assert device == "cpu"

    def test_validate_device_with_auto(self):
        """Test that 'auto' device triggers automatic detection."""
        with (
            patch.object(DeviceManager, "is_cuda_available", return_value=False),
            patch.object(DeviceManager, "is_mps_available", return_value=False),
        ):
            device = DeviceManager.validate_device("auto")
            assert device == "cpu"

    def test_validate_device_invalid_device_string(self):
        """Test that invalid device string raises DeviceUnavailableError."""
        with pytest.raises(DeviceUnavailableError, match="Invalid device"):
            DeviceManager.validate_device("invalid")

    def test_validate_device_cpu_always_available(self):
        """Test that CPU device is always accepted."""
        device = DeviceManager.validate_device("cpu")
        assert device == "cpu"

    def test_cuda_available_when_present(self):
        """Test that CUDA device is returned when available."""
        with patch.object(DeviceManager, "is_cuda_available", return_value=True):
            device = DeviceManager.validate_device("cuda")
            assert device == "cuda"

    def test_mps_available_when_present(self):
        """Test that MPS device is returned when available."""
        with patch.object(DeviceManager, "is_mps_available", return_value=True):
            device = DeviceManager.validate_device("mps")
            assert device == "mps"
