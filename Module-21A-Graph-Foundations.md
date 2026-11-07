# Graph Foundations: Data Models, Matrices and Learning Tasks

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. What makes data a graph?

A graph is $G=(V,E)$, where $V$ is a set of vertices and $E$ is a set of relationships. Edges may be directed or undirected, weighted or unweighted. A node-feature matrix $X\in\mathbb R^{|V|\times d}$ stores node attributes. An adjacency matrix $A\in\{0,1\}^{|V|\times|V|}$ records connectivity.

For a weighted graph, $A_{ij}$ stores edge weight. For a directed graph, generally $A\ne A^\top$. The degree matrix is diagonal:
$$
D_{ii}=\sum_j A_{ij}.
$$

### Common graph learning tasks

- **Node-level:** classify a node, predict its attributes or detect anomalies.
- **Edge-level:** predict whether an edge exists, classify a relation or estimate edge weight.
- **Graph-level:** classify a whole molecule, social network or program graph.
- **Link prediction:** rank candidate edges, often using embeddings $z_u,z_v$ and a score such as $z_u^\top z_v$.

## 2. Permutation equivariance

Node indices are arbitrary labels. If nodes are reordered by permutation matrix $P$, features and adjacency become $PX$ and $PAP^\top$. A node-level GNN should reorder its outputs consistently:
$$
f(PAP^\top,PX)=P f(A,X).
$$
A graph-level prediction should be invariant:
$$
g(PAP^\top,PX)=g(A,X).
$$

## 3. Degree and neighbourhoods

The one-hop neighbourhood of node v is $\mathcal N(v)$. A K-layer message-passing GNN can incorporate information from up to K hops, subject to graph connectivity and the layer's aggregation mechanism.

## 4. Worked mini-example

For a path graph 1--2--3:
$$
A=\begin{bmatrix}0&1&0\\1&0&1\\0&1&0\end{bmatrix},
\qquad
D=\begin{bmatrix}1&0&0\\0&2&0\\0&0&1\end{bmatrix}.
$$
Node 2 has two neighbours; nodes 1 and 3 each have one. This difference motivates degree-aware normalization.

## 5. Flow

```mermaid
flowchart TD
  A[Define nodes and relations] --> B[Choose directed or undirected edges]
  B --> C[Build adjacency and features]
  C --> D[Define node / edge / graph target]
  D --> E[Choose split and evaluation protocol]
```

## 6. Practical checklist

1. Define what one node represents and what one edge means.
2. State whether edges are directed, weighted, typed or temporal.
3. Check isolated nodes, self-loops, duplicate edges and missing features.
4. Define train/validation/test splits at the correct unit. Avoid placing near-duplicate or connected information across splits when it causes leakage.
5. Test permutation equivariance with a random node permutation.

**Primary reading:** Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*, https://arxiv.org/abs/1609.02907.

