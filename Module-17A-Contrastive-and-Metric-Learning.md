# Contrastive Learning and Metric Learning Objectives

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Representation geometry

An encoder maps an input x to an embedding z. A similarity function such as cosine similarity is
$$
\operatorname{sim}(u,v)=\frac{u^\top v}{\|u\|_2\|v\|_2}.
$$
The training objective shapes neighbourhoods in embedding space.

## 2. Contrastive learning

InfoNCE identifies a positive pair among candidate examples:
$$
L_i=-\log\frac{\exp(s_{i,i^+}/\tau)}
{\sum_j\exp(s_{ij}/\tau)}.
$$
The temperature controls the concentration of the softmax distribution.

## 3. Metric learning

Triplet learning uses anchor a, positive p and negative n:
$$
L=\max(0,d(a,p)-d(a,n)+m).
$$
The margin m requires a separation between positive and negative distances.

## 4. Training pipeline

```mermaid
flowchart TD
  A[Example] --> B[Two or more views]
  B --> C[Shared encoder]
  C --> D[Embedding normalization]
  D --> E[Similarity matrix]
  E --> F[Contrastive / metric loss]
  F --> G[Update encoder]
```

## 5. Experimental questions

Vary augmentation strength, temperature, batch size, negative sampling and embedding dimension. Evaluate with retrieval Recall@K, nearest-neighbour classification, clustering metrics and downstream transfer.

**Primary reading:** Chen et al. (2020), SimCLR, https://arxiv.org/abs/2002.05709.

