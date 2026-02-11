"""Unit tests for PIIMaskingPipeline."""

from pii_masking.pipeline import PIIMaskingPipeline


def test_release_memory_api_exists():
    """
    Test that pipeline has release_memory method.
    
    Requirements: 5.2
    """
    # Initialize pipeline
    pipeline = PIIMaskingPipeline(device="cpu")
    
    # Verify release_memory method exists
    assert hasattr(pipeline, "release_memory"), \
        "Pipeline should have release_memory method"
    
    # Verify it's callable
    assert callable(pipeline.release_memory), \
        "release_memory should be callable"
    
    # Verify it can be called without errors
    pipeline.release_memory()
