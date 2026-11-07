# Module 21: Graph Neural Networks and Graph Convolutional Networks

**Level:** Advanced  
**Scope:** Course Core + Essential Foundation  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of graph neural networks and graph convolutional networks through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Explain graph permutation equivariance.
- Write message-passing update.
- Derive normalized GCN propagation.

## Detailed topic and subtopic checklist
- [ ] Nodes, edges, directed/undirected and weighted graphs
- [ ] Adjacency, degree and node features
- [ ] Node-, edge- and graph-level tasks
- [ ] Permutation invariance/equivariance
- [ ] Limitations of flattening graph structure
- [ ] Message passing: message, aggregation and update
- [ ] Sum, mean and max aggregation
- [ ] K-hop neighbourhood
- [ ] Basic GNN layer
- [ ] GCN self-loops and degree normalization
- [ ] Numerical GCN example and applications

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Implement message passing on a tiny graph.
- Calculate a GCN layer by hand and NumPy.
- Compare node and graph pooling.

## Critical interpretation
Graph structure and node ordering must be handled consistently; aggregation affects expressivity.

## Advanced extensions
GraphSAGE, GAT, GIN, temporal GNNs and graph transformers.

## Suggested deliverables
- Concept summary and notation table.
- Mathematical derivation and worked numerical example.
- Architecture or computational-flow diagram.
- Focused notebook with incremental cells.
- Tests or numerical checks for the core operation.
- Short experiment report with limitations.
- References to authoritative sources.

## Completion checklist
- [ ] I can explain the motivation without code.
- [ ] I can define the symbols and tensor dimensions.
- [ ] I can derive or explain the central equations.
- [ ] I have solved a small numerical example.
- [ ] I have implemented the core mechanism where appropriate.
- [ ] I have checked outputs, gradients or invariants.
- [ ] I have interpreted experiments and limitations.
- [ ] I have separated course material from extensions.
