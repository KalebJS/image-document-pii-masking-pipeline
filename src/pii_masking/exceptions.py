"""Custom exception classes for PII masking pipeline."""


class PIIMaskingError(Exception):
    """Base exception for PII masking errors."""
    pass


class ModelLoadError(PIIMaskingError):
    """Model failed to load."""
    pass


class ModelInferenceError(PIIMaskingError):
    """Model inference failed."""
    pass


class RenderError(PIIMaskingError):
    """Text rendering failed."""
    pass


class DeviceUnavailableError(PIIMaskingError):
    """Requested device is not available."""
    pass


class NetworkError(PIIMaskingError):
    """Network operation failed."""
    pass
