"""Property-based tests for device management.

Feature: pii-masking-enhancements
"""

import pytest
from hypothesis import given, strategies as st

from pii_masking.device_manager import DeviceManager
from pii_masking.exceptions import DeviceUnavailableError


# Strategy for valid device strings
valid_devices = st.sampled_from(["cuda", "mps", "cpu"])

# Strategy for invalid device strings
invalid_devices = st.text(min_size=1).filter(
    lambda x: x not in ["cuda", "mps", "cpu", "auto"]
)


@given(device=valid_devices)
def test_property_3_device_validation_accepts_valid_devices(device: str) -> None:
    """
    Property 3: Device Validation
    Validates: Requirements 3.1
    
    For any valid device string ("cuda", "mps", "cpu"), the DeviceManager
    SHALL accept it without raising a validation error.
    
    The returned device may differ from input if the requested device is
    unavailable (e.g., "cuda" -> "cpu" if CUDA not available), but no
    exception should be raised for valid device strings.
    """
    # Should not raise DeviceUnavailableError for valid devices
    result = DeviceManager.validate_device(device)
    
    # Result must be one of the valid devices
    assert result in ["cuda", "mps", "cpu"]
    
    # If the requested device is available, it should be returned
    # Otherwise, it should fallback to CPU
    if device == "cuda":
        if DeviceManager.is_cuda_available():
            assert result == "cuda"
        else:
            assert result == "cpu"
    elif device == "mps":
        if DeviceManager.is_mps_available():
            assert result == "mps"
        else:
            assert result == "cpu"
    else:  # cpu
        assert result == "cpu"


@given(device=invalid_devices)
def test_property_3_device_validation_rejects_invalid_devices(device: str) -> None:
    """
    Property 3: Device Validation
    Validates: Requirements 3.1
    
    For any invalid device string (not "cuda", "mps", "cpu", or "auto"),
    the DeviceManager SHALL raise a DeviceUnavailableError.
    """
    with pytest.raises(DeviceUnavailableError) as exc_info:
        DeviceManager.validate_device(device)
    
    # Error message should indicate the invalid device
    assert device in str(exc_info.value)
    assert "Invalid device" in str(exc_info.value)


def test_property_3_device_validation_auto_detection() -> None:
    """
    Property 3: Device Validation
    Validates: Requirements 3.1
    
    When device is "auto", the DeviceManager SHALL automatically detect
    and return the best available device without raising an error.
    """
    result = DeviceManager.validate_device("auto")
    
    # Result must be one of the valid devices
    assert result in ["cuda", "mps", "cpu"]
    
    # Should match the best available device
    expected = DeviceManager.detect_best_device()
    assert result == expected
