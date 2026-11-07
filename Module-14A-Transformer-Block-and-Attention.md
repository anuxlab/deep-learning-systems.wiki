# Transformer Blocks: Attention, Feedforward Layers and Residual Paths

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Scaled dot-product attention

Given token matrix X, learned projections produce Q, K and V. The score between query i and key j is a scaled dot product:
$$
S=\frac{QK^\top}{\sqrt{d_k}}.
$$
Softmax converts each row to weights and the weighted sum of V creates contextual representations.

## 2. Multi-head attention

Each head learns a different projection subspace. Head outputs are concatenated and projected:
$$
\operatorname{MHA}(X)=\operatorname{Concat}(head_1,\ldots,head_h)W_O.
$$

## 3. Transformer block

A pre-normalization block can be written schematically:
$$
U=X+\operatorname{MHA}(\operatorname{LN}(X)),
$$
$$
Y=U+\operatorname{FFN}(\operatorname{LN}(U)).
$$
Other variants use post-normalization; state the exact architecture when reproducing a model.

## 4. Causal and padding masks

A causal mask blocks future positions. A padding mask blocks positions added only to equalize sequence lengths. Cross-attention uses queries from one sequence and keys/values from another.

```mermaid
flowchart TD
  A[Input states] --> B[LayerNorm]
  B --> C[Q K V projections]
  C --> D[Scaled dot-product attention]
  D --> E[Output projection]
  E --> F[Residual add]
  F --> G[LayerNorm]
  G --> H[Feedforward network]
  H --> I[Residual add]
```

**Primary reading:** Vaswani et al. (2017), https://arxiv.org/abs/1706.03762.

