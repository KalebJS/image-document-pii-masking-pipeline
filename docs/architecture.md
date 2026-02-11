# Architecture

## Overview

The PII masking system uses a hybrid approach combining classical computer vision techniques with modern ML models for optimal quality and practicality.

## Pipeline Flow

```
┌─────────────────────────────────────────────────────────────┐
│                     Input Document + Masks                   │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    Device Selection                          │
│  Auto-detect best available: CUDA > MPS > CPU               │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                 Degradation Analysis                         │
│  • Extract noise characteristics (FFT, Gabor filters)        │
│  • Measure blur (Laplacian variance)                         │
│  • Detect compression artifacts (DCT analysis)               │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              AnyText Text Rendering                          │
│  • Style-aware text generation                               │
│  • Font matching from surrounding context                    │
│  • Character-level control                                   │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              Degradation Synthesis                           │
│  • Apply extracted noise patterns                            │
│  • Match blur characteristics                                │
│  • Simulate compression artifacts                            │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│           Paint by Example Blending                          │
│  • Exemplar-based inpainting                                 │
│  • Style transfer from surrounding region                    │
│  • Seamless boundary blending                                │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  Masked Document Output                      │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. PIIMaskingPipeline

Main orchestrator that coordinates all components.

**Responsibilities:**
- Device management and validation
- Model loading and caching
- Region processing coordination
- Memory management

**Key Methods:**
- `mask_document()` - Process document with mask regions
- `release_memory()` - Clean up GPU resources

### 2. DeviceManager

Handles device detection and validation.

**Responsibilities:**
- Auto-detect best available device
- Validate device availability
- Handle fallback scenarios

**Device Priority:**
1. CUDA (NVIDIA GPUs)
2. MPS (Apple Silicon)
3. CPU (fallback)

### 3. ModelLoader

Manages ML model downloads and caching.

**Responsibilities:**
- Download models from HuggingFace/GitHub
- Cache models locally
- Verify model integrity
- Handle network errors with retries

**Cached Models:**
- Paint by Example: `~/.cache/huggingface/`
- AnyText: `~/.cache/anytext/`

### 4. DegradationAnalyzer

Analyzes document degradation characteristics.

**Techniques:**
- **Noise Analysis**: FFT spectrum analysis, Gabor filters
- **Blur Detection**: Laplacian variance
- **Compression Artifacts**: DCT coefficient analysis
- **Texture Analysis**: Local binary patterns

**Output:**
```python
DegradationCharacteristics(
    noise_level=0.15,
    blur_sigma=1.2,
    jpeg_quality=85,
    texture_features=[...]
)
```

### 5. DegradationSynthesizer

Applies degradation to rendered text.

**Techniques:**
- Gaussian noise injection
- Gaussian blur
- JPEG compression simulation
- Texture synthesis

### 6. AnyTextRenderer

Renders replacement text with style matching.

**Features:**
- Character-level control
- Font style extraction
- Size inference from bounding box
- Multilingual support

**Model:**
- Based on Stable Diffusion with character-aware attention
- Trained on diverse text-in-image datasets

### 7. PaintByExampleBlender

Blends rendered text using exemplar-based inpainting.

**Features:**
- Reference-guided inpainting
- Style transfer from surrounding region
- Seamless boundary blending

**Model:**
- Based on Stable Diffusion Inpainting
- Uses surrounding pixels as style reference

## Data Flow

### Input

```python
MaskRegion(
    bbox=BoundingBox(x1=100, y1=200, x2=300, y2=250),
    replacement_text="John Smith",
    font_size=24,  # optional
)
```

### Processing Steps

1. **Extract Region Context**
   - Crop surrounding area (±20px padding)
   - Analyze degradation characteristics

2. **Render Text**
   - Use AnyText with style reference
   - Apply font size (specified or inferred)

3. **Apply Degradation**
   - Match noise level
   - Match blur characteristics
   - Simulate compression

4. **Blend**
   - Use Paint by Example with reference
   - Composite into original document

### Output

```python
MaskingResult(
    image=PIL.Image,
    degradation_characteristics=DegradationCharacteristics(...),
    processing_time=2.3,
    device_used="mps",
)
```

## Error Handling

### Strategy: Fail Fast

- No silent fallbacks
- Clear error messages
- Actionable suggestions

### Exception Hierarchy

```
PIIMaskingError (base)
├── ModelLoadError
│   ├── NetworkError
│   └── CorruptedModelError
├── ModelInferenceError
├── RenderError
├── DeviceUnavailableError
└── ValidationError
```

### Recovery Mechanisms

- **Network Errors**: Retry with exponential backoff (3 attempts)
- **Corrupted Cache**: Automatic re-download (1 attempt)
- **Device Unavailable**: Automatic fallback to next best device
- **All Other Errors**: Fail immediately with context

## Performance Considerations

### Memory Management

- **Lazy Loading**: Models loaded only when needed
- **Model Reuse**: Single model instance per pipeline
- **Tensor Cleanup**: Clear intermediate tensors after each region
- **Memory Monitoring**: Log warnings at 80% GPU memory usage

### Optimization Strategies

1. **Device Selection**: Auto-select fastest available device
2. **Precision**: float16 on CUDA, float32 on MPS/CPU
3. **Batch Processing**: Process multiple regions together
4. **Caching**: Aggressive model caching

### Benchmarks

| Device | Regions/sec | Memory | First Run |
|--------|-------------|--------|-----------|
| CPU    | 0.3         | 2GB    | 30s       |
| MPS    | 2.5         | 4GB    | 15s       |
| CUDA   | 5.0         | 6GB    | 10s       |

## Testing Strategy

### Dual Approach

1. **Unit Tests**: Specific examples and edge cases
2. **Property Tests**: Universal properties across all inputs

### Property Examples

- Device validation accepts only valid devices
- Model loading creates cache on first download
- Cache loading avoids re-download
- Model reuse across multiple regions
- Memory cleanup after processing

### Test Organization

```
tests/
├── unit/
│   ├── test_device_manager.py
│   ├── test_model_loader.py
│   ├── test_degradation.py
│   └── test_blending.py
├── property/
│   ├── test_device_properties.py
│   ├── test_caching_properties.py
│   └── test_resource_properties.py
└── integration/
    ├── test_full_pipeline.py
    └── test_visual_quality.py
```

## Extension Points

### Custom Blenders

```python
class CustomBlender:
    def blend(
        self,
        source: Image,
        rendered: Image,
        mask: Image,
        bbox: BoundingBox,
    ) -> Image:
        # Custom blending logic
        pass
```

### Custom Renderers

```python
class CustomRenderer:
    def render_text(
        self,
        source: Image,
        region: MaskRegion,
    ) -> Image:
        # Custom rendering logic
        pass
```

### Custom Degradation

```python
class CustomDegradationAnalyzer:
    def analyze(self, image: Image, bbox: BoundingBox) -> DegradationCharacteristics:
        # Custom analysis logic
        pass
```

## Future Enhancements

1. **TextDoctor Integration**: When available, use for document-specific inpainting
2. **Batch Processing**: Parallel processing of multiple documents
3. **Quality Metrics**: Automated quality assessment (LPIPS, OCR accuracy)
4. **Fine-tuning**: Domain-specific model fine-tuning
5. **Web API**: REST API for cloud deployment
