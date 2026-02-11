# PII Masking with Style-Preserving Inpainting: Research Summary

## Problem Statement
Replace PII (Personally Identifiable Information) in real documents (contracts, forms, etc.) with synthetic values while preserving the document's visual characteristics:
- Noise patterns
- Compression artifacts
- Scanning distortions
- Paper texture
- Ink degradation
- Font rendering quality

## Key Challenge
Standard text replacement or simple inpainting produces clean, synthetic-looking text that stands out against degraded document backgrounds.

---

## Approach Categories

### 1. **Text-Guided Diffusion Inpainting** ⭐ RECOMMENDED
Control what text appears in masked regions while matching surrounding style.

#### Key Methods:

**a) AnyText (2023)**
- [Paper](https://arxiv.org/html/2311.03054v4)
- Multilingual visual text generation with character-aware diffusion
- Can render specific text with style matching
- Handles complex layouts and multiple text regions
- **Pros**: Precise text control, multilingual, style-aware
- **Cons**: May require fine-tuning for document-specific degradation

**b) TextDiffuser / TextDiffuser-2 (2023-2024)**
- [GitHub](https://github.com/microsoft/unilm/tree/master/textdiffuser)
- Character-level control for text rendering in images
- Two-stage: layout generation + character rendering
- **Pros**: High-quality text rendering, good for scene text
- **Cons**: Primarily designed for natural images, not degraded documents

**c) GlyphMastero (CVPR 2025)**
- [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_GlyphMastero_A_Glyph_Encoder_for_High-Fidelity_Scene_Text_Editing_CVPR_2025_paper.pdf)
- Glyph encoder for high-fidelity scene text editing
- Preserves style while changing text content
- **Pros**: Latest approach, high fidelity
- **Cons**: Very new, may have limited availability

**d) TextCtrl (NeurIPS 2024)**
- Diffusion-based scene text editing with prior guidance control
- Style-preserving text editing
- **Pros**: Explicit style preservation mechanisms
- **Cons**: Focused on scene text, not document text

---

### 2. **Document-Specific Diffusion Models** ⭐⭐ HIGHLY RECOMMENDED

#### **TextDoctor (March 2025)** 🔥 NEWEST
- [Paper](https://arxiv.org/abs/2503.04021)
- **Specifically designed for document inpainting**
- Patch pyramid diffusion for high-resolution documents
- Handles various document degradation types
- Generalizes to unseen document styles
- **Pros**: Purpose-built for documents, handles high-res, style-agnostic
- **Cons**: Very new (March 2025), implementation may not be widely available yet
- **Best fit for your use case**

#### **DocDiff (ACM MM 2023)**
- [Paper](https://arxiv.org/abs/2305.03892) | [GitHub](https://github.com/Royalvice/DocDiff)
- Document enhancement via residual diffusion
- Handles degraded/historical documents
- Preserves document characteristics while enhancing
- **Pros**: Proven for document restoration, available implementation
- **Cons**: Focused on enhancement, not text replacement

---

### 3. **Reference-Based / Exemplar-Based Inpainting**
Use surrounding document texture as a style reference.

#### **Paint by Example (CVPR 2023)**
- [Paper](https://arxiv.org/abs/2211.13227) | [GitHub](https://github.com/Fantasy-Studio/Paint-by-Example)
- [Hugging Face](https://huggingface.co/docs/diffusers/en/api/pipelines/paint_by_example)
- Exemplar-based image editing with diffusion
- Uses reference image to guide inpainting style
- **Pros**: Well-established, available in Diffusers library
- **Cons**: Not text-aware, requires combining with text rendering

#### **IP-Adapter**
- [GitHub](https://github.com/tencent-ailab/IP-Adapter)
- Image prompt adapter for Stable Diffusion
- Can condition generation on reference images
- **Pros**: Flexible, works with existing SD models
- **Cons**: Requires careful prompt engineering for text

#### **ControlNet Reference-Only Mode**
- Uses reference image to transfer style/texture
- AdaIN (Adaptive Instance Normalization) for style transfer
- **Pros**: Real-time, preserves structure
- **Cons**: May not handle text rendering well

---

### 4. **Classical Texture Synthesis + Modern Text Rendering**
Hybrid approach combining traditional and modern techniques.

#### **Approach**:
1. Extract texture/noise characteristics from surrounding document
2. Generate replacement text with matching characteristics
3. Blend using Poisson blending or alpha compositing

#### **Components**:
- **Texture Analysis**: Gabor filters, FFT analysis for noise patterns
- **Text Rendering**: Modern OCR-based font matching
- **Degradation Synthesis**: Add noise, compression artifacts, blur
- **Blending**: Poisson editing, multi-band blending

**Pros**: Full control, interpretable, fast
**Cons**: May not capture complex degradation patterns

---

### 5. **Style Transfer + Text Inpainting**
Two-stage approach.

#### **AdaIN (Adaptive Instance Normalization)**
- [Paper](https://arxiv.org/abs/1703.06868)
- Real-time arbitrary style transfer
- Transfer texture/degradation from document to clean text
- **Pros**: Fast, well-understood
- **Cons**: May lose text legibility

#### **Process**:
1. Render clean replacement text
2. Apply style transfer using surrounding document as style reference
3. Composite into document

---

## Recommended Implementation Strategy

### **Option A: TextDoctor-Based (Cutting Edge)** 🏆
```
1. Use TextDoctor for document-aware inpainting
2. Provide masked region + text prompt for replacement
3. Model preserves document degradation automatically
```
**Best for**: Production system, highest quality
**Challenge**: Very new, may need to wait for official implementation

### **Option B: Hybrid Approach (Practical)** ⭐
```
1. Use AnyText or TextDiffuser for text rendering with style
2. Extract degradation characteristics from surrounding area
3. Apply degradation to rendered text
4. Use Paint by Example or IP-Adapter for final blending
```
**Best for**: Near-term implementation with available tools

### **Option C: Classical + ML (Fast Prototype)**
```
1. Analyze document degradation (noise, blur, compression)
2. Render replacement text with matched font
3. Apply synthetic degradation matching analysis
4. Poisson blend into document
```
**Best for**: Quick prototype, full control

---

## Implementation Considerations

### **Text Control Methods**:
1. **Direct text prompts**: "Replace with 'John Smith'"
2. **OCR + template**: Extract font/size, render with degradation
3. **Character-level guidance**: Use glyph encoders for precise control

### **Style Preservation Methods**:
1. **Reference conditioning**: Use surrounding pixels as style guide
2. **Degradation modeling**: Explicitly model noise, blur, artifacts
3. **Adversarial training**: Train discriminator to detect synthetic text

### **Quality Metrics**:
- **Visual consistency**: LPIPS, SSIM with surrounding regions
- **Text legibility**: OCR accuracy on replaced text
- **Degradation matching**: Texture similarity, noise spectrum analysis

---

## Tools & Libraries

### **Available Now**:
- **Diffusers** (Hugging Face): Paint by Example, IP-Adapter, Stable Diffusion Inpainting
- **AnyText**: [GitHub implementation available](https://github.com/tyxsspa/AnyText)
- **TextDiffuser**: [Microsoft UniLM](https://github.com/microsoft/unilm/tree/master/textdiffuser)
- **DocDiff**: [GitHub](https://github.com/Royalvice/DocDiff)

### **Coming Soon**:
- **TextDoctor**: Watch [arXiv](https://arxiv.org/abs/2503.04021) for code release
- **GlyphMastero**: CVPR 2025, likely code release soon

---

## Next Steps

1. **Prototype with Paint by Example + AnyText**
   - Use Paint by Example for style-aware inpainting
   - Use AnyText for text rendering control
   - Combine in two-stage pipeline

2. **Monitor TextDoctor release**
   - Most promising for document-specific use case
   - Sign up for notifications on GitHub/arXiv

3. **Build degradation analysis module**
   - Extract noise characteristics
   - Measure compression artifacts
   - Analyze font rendering quality

4. **Create evaluation dataset**
   - Real contracts with known PII
   - Ground truth replacements
   - Human evaluation of visual consistency

---

## References

### Key Papers:
1. TextDoctor (2025): https://arxiv.org/abs/2503.04021
2. AnyText (2023): https://arxiv.org/abs/2311.03054
3. Paint by Example (2023): https://arxiv.org/abs/2211.13227
4. DocDiff (2023): https://arxiv.org/abs/2305.03892
5. GlyphMastero (2025): CVPR 2025
6. TextDiffuser (2023): https://github.com/microsoft/unilm/tree/master/textdiffuser
7. AdaIN (2017): https://arxiv.org/abs/1703.06868

### Related Work:
- GuidPaint (2025): Class-guided inpainting (your original paper)
- IP-Adapter: https://github.com/tencent-ailab/IP-Adapter
- ControlNet: https://github.com/lllyasviel/ControlNet
