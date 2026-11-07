# Message Passing Neural Networks and Graph Convolutional Networks

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Message passing as a general recipe

At layer l, node v receives messages from neighbours, aggregates them and updates its representation:
$$
m_v^{(l)}=\operatorname{AGG}_{u\in\mathcal N(v)}
\phi^{(l)}(h_v^{(l)},h_u^{(l)},e_{uv}),
$$
$$
h_v^{(l+1)}=\psi^{(l)}(h_v^{(l)},m_v^{(l)}).
$$
The aggregator should be permutation invariant to the order in which neighbours are enumerated. Common choices include sum, mean and max.

## 2. GCN normalization

Add self-loops $\tilde A=A+I$, define $\tilde D_{ii}=\sum_j\tilde A_{ij}$ and normalize:
$$
\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}.
$$
Then a GCN layer is
$$
H^{(l+1)}=\sigma(\hat A H^{(l)}W^{(l)}).
$$
Self-loops allow each node to retain its own features. Symmetric degree normalization controls scale across nodes with different degrees.

## 3. Hand-checkable example

For the path 1--2--3, after adding self-loops:
$$
\tilde A=\begin{bmatrix}1&1&0\\1&1&1\\0&1&1\end{bmatrix},
\quad \tilde D=\operatorname{diag}(2,3,2).
$$
The normalized contribution from node j to node i is scaled by $1/\sqrt{\tilde d_i\tilde d_j}$. Compute this matrix before multiplying by feature matrix X.

## 4. Architecture flow

```mermaid
flowchart TD
  A[Node features H0] --> B[Aggregate neighbours]
  B --> C[Degree normalization]
  C --> D[Linear transformation W]
  D --> E[Activation]
  E --> F[H next]
  F --> G{More layers?}
  G -->|Yes| B
  G -->|No| H[Task-specific prediction head]
```

## 5. Model families

- **GCN:** normalized neighbourhood smoothing followed by a learned linear map.
- **GraphSAGE:** samples and aggregates neighbourhood information; supports inductive settings.
- **GAT:** learns attention weights over neighbours.
- **GIN:** uses sum aggregation and an MLP to obtain strong discriminative power under its assumptions.

## 6. Implementation discipline

Use sparse adjacency for large graphs. Be explicit about whether rows index receiving nodes or sending nodes. Verify that the matrix multiplication implements the intended direction. Compare a tiny graph's output against a manual calculation.

**Primary readings:** Kipf & Welling, https://arxiv.org/abs/1609.02907; Hamilton et al. (GraphSAGE), https://arxiv.org/abs/1706.02216; Veličković et al. (GAT), https://arxiv.org/abs/1710.10903.

