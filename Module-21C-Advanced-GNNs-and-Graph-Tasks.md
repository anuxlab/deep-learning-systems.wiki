# Advanced GNNs, Graph Tasks and Limitations

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Beyond the basic GCN

Real graphs may be heterogeneous, temporal, dynamic, attributed or extremely large. Advanced models address different structures:
- Heterogeneous GNNs use node and edge types.
- Temporal GNNs model time-stamped interactions.
- Graph attention learns neighbour importance.
- Graph transformers combine attention with structural or positional information.
- Sampling-based methods reduce the cost of large neighbourhood expansion.

## 2. Readout functions

For graph classification, node embeddings must be pooled into a graph representation:
$$
h_G=\operatorname{READOUT}(\{h_v:v\in V\}).
$$
Sum, mean and max pooling are common. Sum retains graph-size information; mean normalizes by node count; max captures strongest feature responses.

## 3. Limitations

- **Oversmoothing:** repeated propagation can make node embeddings increasingly similar.
- **Oversquashing:** information from many distant nodes is compressed into fixed-size vectors.
- **Heterophily:** connected nodes may have different labels or features, weakening simple smoothing assumptions.
- **Expressivity limits:** message-passing GNNs have known limits in distinguishing some graph structures.
- **Scalability:** neighbourhood expansion can grow rapidly with depth.

## 4. Evaluation

Use splits that reflect the deployment setting: random edge split, temporal split, inductive node split or graph-level split. State whether test nodes or edges were visible during training. Report per-class and per-graph metrics when appropriate.

## 5. Flow

```mermaid
flowchart TD
  A[Graph characteristics] --> B{Graph regime}
  B --> C[Homogeneous static]
  B --> D[Heterogeneous]
  B --> E[Temporal / dynamic]
  B --> F[Large-scale]
  C --> G[GCN / GIN / GAT]
  D --> H[Typed message passing]
  E --> I[Temporal graph model]
  F --> J[Sampling / mini-batching]
  G --> K[Task-specific evaluation]
  H --> K
  I --> K
  J --> K
```

**Primary reading:** Xu et al. (2019), *How Powerful are Graph Neural Networks?*, https://arxiv.org/abs/1810.00826.

