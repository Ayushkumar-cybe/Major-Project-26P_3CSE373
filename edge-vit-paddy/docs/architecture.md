# Edge Vision Transformer Architecture

## 1. System Pipeline Overview

```
Input Image (224×224×3)
       │
       ▼
[ResNet-18 Feature Extractor] ──► Feature Map (7×7×512)
       │
       ▼
[Patch / Token Embedding]     ──► 49 Spatial Tokens + 1 [CLS] Token
       │
       ▼
[ViT Transformer Encoder]     ──► 4× Layers (MHSA 8 heads + MLP)
       │
       ▼
[Global CLS Token Feature]    ──► (1, 256) Representation Vector
       │
       ▼
[MLP Classification Head]     ──► Softmax Logits across Num Classes
       │
       ▼
[Optimization & Runtime]      ──► ONNX INT8 Quantization (Sub-15ms edge latency)
       │
       ▼
[Service & UI]                ──► Streamlit Web App + PostgreSQL Log + Agronomic Plan
```

## 2. Layer Specifications

### Backbone (ResNet-18)
- Pretrained weights: ImageNet-1K
- Output spatial resolution: $7 \times 7 \times 512$
- Layer freezing: Optional selective freeze on conv1 through layer3 for small dataset fine-tuning

### Transformer Encoder
- Patches: $7 \times 7 = 49$ tokens
- Token Dimension ($D$): 256
- Multi-Head Self-Attention: 8 heads (head dimension = 32)
- Depth: 4 Transformer Encoder blocks
- Feed-Forward expansion ratio: 4× (1024 intermediate dimension)
- Classification Token: Learnable [CLS] token prepended to token sequence

### Head
- `Linear(256 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> num_classes)`
- Configurable dynamically from `config.yaml`

## 3. Database Schema
- **`predictions`**: Stores timestamp, image location, classified label, all probabilities, latency in milliseconds, and customized remediation JSON.
- **`reports`**: Stores aggregated batch diagnostic summaries.
- **`users`**: Optional user account management.
