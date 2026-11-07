# Multimodal Deep Learning: Vision, Audio, Video and Language

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Modalities and alignment

Multimodal models combine information from different data types. Images may be represented as patches or encoded features; audio as spectrograms, codec tokens or learned representations; video as sequences of frames or spatiotemporal tokens. Text provides language context or supervision.

## 2. Fusion strategies

- **Early fusion:** combine modality features before deep processing.
- **Late fusion:** combine predictions or high-level representations.
- **Cross-attention:** let one modality attend to another.
- **Shared embedding space:** train different encoders to map aligned inputs into a common representation.

A contrastive alignment objective may use paired image and text embeddings:
$$
s_{ij}=\frac{z_i^{(image)\top}z_j^{(text)}}{\tau}.
$$

## 3. Architecture flow

```mermaid
flowchart TD
  A[Image] --> B[Vision encoder]
  C[Audio] --> D[Audio encoder]
  E[Text] --> F[Text encoder]
  B --> G[Shared multimodal representation]
  D --> G
  F --> G
  G --> H[Cross-modal reasoning / generation]
  H --> I[Task output]
```

## 4. Evaluation and limitations

Evaluate each modality separately and jointly. Check alignment quality, missing-modality robustness, temporal grounding, hallucination, data leakage, fairness and modality-specific failure cases. A model that describes an image fluently may still misidentify objects or relations.

**Reading:** Radford et al. (2021), CLIP, https://arxiv.org/abs/2103.00020; Alayrac et al. (2022), Flamingo, https://arxiv.org/abs/2204.14198.

