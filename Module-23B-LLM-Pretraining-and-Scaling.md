# LLM Pretraining, Transformer Backbones and Scaling

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Decoder-only Transformer

A decoder-only model applies causal self-attention so that token t cannot access positions greater than t. Each block contains normalization, masked multi-head attention, residual pathways and an MLP/FFN.

The causal attention operation is
$$
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,
$$
where $M_{ij}$ is zero for allowed positions and a large negative value for disallowed future positions.

## 2. Training objective and data pipeline

The model predicts the next token at each position. Training requires tokenized sequences, attention masks, shifted labels, batching, optimizer updates, learning-rate scheduling and checkpointing. Data deduplication and contamination checks are important parts of the pipeline.

## 3. Scaling considerations

Parameter count is only one resource. Training cost depends on tokens processed, sequence length, architecture, hardware utilization and optimizer state. Data quality and token distribution influence what the model learns.

## 4. Training flow

```mermaid
flowchart TD
  A[Curated corpus] --> B[Deduplicate and filter]
  B --> C[Tokenizer and packing]
  C --> D[Token batches and masks]
  D --> E[Forward pass]
  E --> F[Next-token loss]
  F --> G[Backward pass]
  G --> H[Optimizer and scheduler]
  H --> I[Checkpoint and evaluation]
  I --> D
```

## 5. Evaluation during pretraining

Track training and validation loss, tokens per second, gradient norms, learning rate, GPU memory and checkpoint health. Use held-out data with known provenance. Perplexity should be compared only under compatible tokenization and evaluation conditions.

**Reading:** Kaplan et al. (2020), https://arxiv.org/abs/2001.08361; Hoffmann et al. (2022), https://arxiv.org/abs/2203.15556.

