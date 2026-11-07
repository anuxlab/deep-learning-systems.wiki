# Module 21: Graph Neural Networks and Graph Convolutional Networks

**Level:** Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Graphs represent entities and relationships without requiring a regular grid. A graph neural network updates node representations by collecting and aggregating information from neighbours. Graph convolution is one important family, with normalization choices that control how messages are combined.

### How the ideas develop

Review adjacency matrices, degree and node features. Define message, aggregation and update functions, then derive a simple GCN layer. Explore node, edge and graph-level tasks, permutation equivariance and oversmoothing.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain graph permutation equivariance.
- Write message-passing update.
- Derive normalized GCN propagation.

## Prerequisites and connections

Modules 01–03 and 06–08 provide tensor operations, graph-related linear algebra, learning objectives and optimization foundations.

**Useful background**
- [[Module-01|Module 01: Linear Algebra and Tensor Operations]]
- [[Module-03|Module 03: Probability and Statistics]]
- [[Module-06|Module 06: Loss Functions]]
- [[Module-07|Module 07: Backpropagation]]
- [[Module-08|Module 08: Optimization]]

**Where these ideas are used next**
- [[Module-17|Module 17: Representation Learning]]
- [[Module-22|Module 22: Transfer Learning]]
- [[Module-23|Module 23: Graph-Based Multimodal Applications]]

## Navigation
- [[Module-21-Lesson-Map|Lesson Map]]
- [[Module-21-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-21-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-21-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-21-Research-Extensions|Research Extensions]]
- [[Module-21-graph-neural-networks-graph-convolutional-networks|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-21-Lesson-01|Nodes, edges, directed/undirected and weighted graphs]]
2. [[Module-21-Lesson-02|Adjacency, degree and node features]]
3. [[Module-21-Lesson-03|Node-, edge- and graph-level tasks]]
4. [[Module-21-Lesson-04|Permutation invariance/equivariance]]
5. [[Module-21-Lesson-05|Limitations of flattening graph structure]]
6. [[Module-21-Lesson-06|Message passing: message, aggregation and update]]
7. [[Module-21-Lesson-07|Sum, mean and max aggregation]]
8. [[Module-21-Lesson-08|K-hop neighbourhood]]
9. [[Module-21-Lesson-09|Basic GNN layer]]
10. [[Module-21-Lesson-10|GCN self-loops and degree normalization]]
11. [[Module-21-Lesson-11|Numerical GCN example and applications]]

## How to complete this module
1. Study the lessons in prerequisite order.
2. Write a notation sheet and derive central equations.
3. Solve at least one hand-worked example per major mechanism.
4. Implement core operations where appropriate.
5. Verify outputs and gradients.
6. Complete conceptual and coding exercises.
7. Record limitations and research extensions.

## Completion status
- [ ] Conceptual understanding
- [ ] Mathematical derivations
- [ ] Worked numerical examples
- [ ] NumPy implementation (where applicable)
- [ ] PyTorch implementation (where applicable)
- [ ] Tests and numerical verification
- [ ] Experiments and interpretation
- [ ] Revision and self-assessment


## Focused subtopics

This subject is intentionally split into independent learning units because graph representation, message passing, GCN mathematics and advanced graph tasks require different prerequisites and evaluation methods.

- [[Module-21A-Graph-Foundations|21A — Graph Foundations: Data Models, Matrices and Learning Tasks]]
- [[Module-21B-Message-Passing-and-GCN|21B — Message Passing and Graph Convolutional Networks]]
- [[Module-21C-Advanced-GNNs-and-Graph-Tasks|21C — Advanced GNNs, Graph Tasks and Limitations]]

## Technical chapter

### 1. Why this area matters

A graph is a set of nodes and edges, often represented by an adjacency matrix A and node-feature matrix X. GNNs learn node representations by repeatedly aggregating information from neighbours. Graph-level and edge-level tasks require different readout or prediction heads.

### 2. Core mathematical formulation

A common GCN layer is
$$
H^{(l+1)}=\sigma\left(
\tilde D^{-1/2}\tilde A\tilde D^{-1/2}
H^{(l)}W^{(l)}
\right),
$$
where $\tilde A=A+I$ adds self-loops and $\tilde D_{ii}=\sum_j\tilde A_{ij}$.

A message-passing layer has the general form
$$
m_v^{(l)}=\operatorname{AGG}_{u\in\mathcal N(v)}
\phi(h_v^{(l)},h_u^{(l)},e_{uv}),
\quad
h_v^{(l+1)}=\psi(h_v^{(l)},m_v^{(l)}).
$$

### 3. Worked reasoning example

For an undirected three-node path, the middle node has degree 2 and each endpoint degree 1. Adding self-loops gives degrees 2, 3 and 2. Normalization prevents high-degree nodes from dominating solely because they have many neighbours.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Graph: nodes, edges, features] --> B[Neighbourhood aggregation]
  B --> C[Node representation update]
  C --> D[Repeat K layers]
  D --> E{Prediction task}
  E --> F[Node classification]
  E --> G[Link prediction]
  E --> H[Graph classification]
```

### 5. Implementation and verification

Start with a tiny graph and compute the normalized adjacency by hand. Compare a NumPy GCN forward pass with PyTorch Geometric or DGL. Test permutation equivariance by reordering nodes and consistently reordering A and X.

### 6. Common failure modes and misconceptions

A GNN is not simply an MLP over node features; topology changes message flow. Oversmoothing can make node embeddings indistinguishable with depth. Oversquashing compresses information from large receptive fields. The adjacency convention (row/column source) must be explicit.

### 7. Advanced and research directions

Study GraphSAGE, GAT, GIN, heterogeneous graphs, temporal graphs, positional/structural encodings, graph transformers and expressivity limits.

### 8. Suggested practical assignment

1. Reproduce the smallest mathematical example by hand.
2. Implement the central operation using NumPy.
3. Implement the same operation using PyTorch.
4. Compare outputs and gradients with numerical tolerances.
5. Change one assumption or hyperparameter and document what changes.
6. Record environment, random seed, data split, compute budget and limitations.

### 9. Completion criteria

- [ ] Explain the motivation and assumptions without notes.
- [ ] Derive the principal equations and define every symbol.
- [ ] Complete at least one worked numerical example.
- [ ] Trace tensor shapes through the computation.
- [ ] Implement and test the central mechanism.
- [ ] Explain at least two failure modes.
- [ ] Read one primary paper and summarize its contribution and limitations.


> **Content status:** This page now contains a technical chapter and a practical learning specification. The linked lesson pages provide focused subtopic treatment; experiments are not claimed complete until their result logs are added.
