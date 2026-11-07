[[Module-21|Module 21 home]] | [[Module-21-Lesson-05|← Previous lesson]] | [[Module-21-Lesson-07|Next lesson →]]

# Lesson 06: Message passing: message, aggregation and update

**Parent module:** Module 21 — Graph Neural Networks and Graph Convolutional Networks  
**Scope:** Course Core + Essential Foundation

## Learning purpose
Understand this concept as part of the larger module. Begin with its motivation and prerequisite ideas before moving to equations or implementation.

## What to learn
- Precise definition and terminology.
- Motivation: what problem does this concept address?
- Assumptions and where the concept applies.
- Mathematical formulation, with every symbol defined.
- Tensor shapes and computational interpretation, where relevant.
- A small worked example.
- Common misconceptions and failure cases.
- Connections to earlier and later lessons.

## Mathematical treatment
Document the relevant equations and derive them step by step. Include at least one numerical example that can be checked manually. If the concept is not primarily mathematical, explain its algorithmic or architectural mechanism instead.

## Implementation and verification
Where applicable:
- Build a minimal NumPy implementation.
- Reproduce the operation in PyTorch.
- Test shapes, boundary cases and numerical stability.
- Compare outputs or gradients against an independent calculation.

## Check your understanding
1. State the concept in your own words.
2. What assumptions does it make?
3. How does it connect to the other lessons in this module?
4. What would fail if one of its assumptions were violated?

## Further study
Consult the module references and the original/authoritative source for this topic. Add citations when this lesson is expanded into a full textbook page.


---

[[Module-21|Module 21 home]] | [[Module-21-Lesson-05|← Previous lesson]] | [[Module-21-Lesson-07|Next lesson →]]


## Focused technical explanation

### Concept and role

**Message passing: message, aggregation and update** should be understood in relation to the central problem of Module 21: A graph is a set of nodes and edges, often represented by an adjacency matrix A and node-feature matrix X. GNNs learn node representations by repeatedly aggregating information from neighbours. Graph-level and edge-level tasks require different readout or prediction heads.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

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

### How to reason through the topic

For an undirected three-node path, the middle node has degree 2 and each endpoint degree 1. Adding self-loops gives degrees 2, 3 and 2. Normalization prevents high-degree nodes from dominating solely because they have many neighbours.

### Practical verification

Start with a tiny graph and compute the normalized adjacency by hand. Compare a NumPy GCN forward pass with PyTorch Geometric or DGL. Test permutation equivariance by reordering nodes and consistently reordering A and X.

### Misconceptions to avoid

A GNN is not simply an MLP over node features; topology changes message flow. Oversmoothing can make node embeddings indistinguishable with depth. Oversquashing compresses information from large receptive fields. The adjacency convention (row/column source) must be explicit.

### Exercises

1. Give a precise definition of **Message passing: message, aggregation and update** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 21 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
