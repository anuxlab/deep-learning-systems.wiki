# Module 21: Graph Neural Networks and Graph Convolutional Networks

**Curriculum part:** Specialized and Modern Deep Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

GNNs model relational data where examples are nodes, edges or whole graphs. Message passing aggregates information from neighbours.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 01–03, 06–09 and basic graph theory.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

A graph G=(V,E) has nodes, edges and optional features. Tasks include node classification, link prediction and graph classification. Graphs have no canonical node order. A message-passing layer forms neighbour messages, aggregates with a permutation-invariant function such as sum/mean/max, then updates node state. A k-layer model receives information from at most k-hop neighbourhoods. GCN adds self-loops and degree normalization. Deep message passing can oversmooth node representations.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
H^{(l+1)}=\sigma(\widetilde{D}^{-1/2}\widetilde{A}\widetilde{D}^{-1/2}H^{(l)}W^{(l)})
$$

$Ã=A+I$, $D̃_ii=Σ_j Ã_ij$; GCN `H^(l+1)=σ(D̃^(−1/2)ÃD̃^(−1/2)H^lW^l)`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

If two neighbours have scalar features 2 and 4, mean aggregation gives 3 and sum gives 6. They encode different degree sensitivity. Self-loops allow a node's own feature to contribute.

Use the example as a check on notation and implementation. Change one input at a time and verify how the output changes; this is often more informative than immediately moving to a large dataset.

## 7. Computational workflow

```mermaid
flowchart TD
    A[Define the problem and data] --> B[Identify mathematical objects]
    B --> C[Write equations and tensor shapes]
    C --> D[Work through a small numerical case]
    D --> E[Implement the operation]
    E --> F[Verify outputs and gradients]
    F --> G[Evaluate limitations and connect to later modules]
```

## 8. Implementation and verification

Compute normalized adjacency for a three-node graph by hand. Test permutation equivariance by relabeling nodes. Use graph-level splits where shared nodes could leak across train/test.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-21-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Random node splits can leak graph structure. Self-loop and normalization conventions matter. Message passing has expressivity limits and can oversmooth or oversquash information.

## 10. Advanced directions

Study GraphSAGE, GAT, GIN, heterogeneous and temporal GNNs, graph transformers and structural encodings.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-21-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-21-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-21-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-21-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 22: Transfer Learning, Domain Adaptation and Foundation Models](Module-22) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.
- [Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR.
- Gilmer, J., et al. (2017). Neural message passing for quantum chemistry. ICML.
- Xu, K., et al. (2019). How powerful are graph neural networks? ICLR.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-21-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
