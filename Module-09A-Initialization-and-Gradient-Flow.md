# 09A — Weight Initialization, Symmetry Breaking and Signal Propagation

<sub>Focused study page · Parent: [[Module-09|Module 09]]</sub>

## Starting point

This focused chapter develops one part of **Weight Initialization, Normalization and Gradient Flow**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand why initialization scale affects activations and gradients and why identical neuron initialization prevents diverse feature learning.

## Mathematical formulation

Xavier/Glorot normal:
$$W_{ij}\sim\mathcal N\left(0,\frac{2}{n_{in}+n_{out}}\right).$$

He/Kaiming normal for ReLU:
$$W_{ij}\sim\mathcal N\left(0,\frac{2}{n_{in}}\right).$$

## Worked example and intuition

If fan-in is 100, He variance is 0.02 and standard deviation is approximately 0.141. Compare with a naive unit-variance initialization, which may produce much larger activations.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Choose activation and layer] --> B[Compute fan-in / fan-out]
 B --> C[Select initialization scale]
 C --> D[Measure activation variance]
 D --> E[Measure gradient variance]
 E --> F{Stable?}
 F -->|No| C
 F -->|Yes| G[Begin training]
```

## Practical implementation and verification

Compare zero, small random, Xavier and He initialization in a multilayer network. Plot activation and gradient variance by layer.

## Common misconceptions and failure modes

All-zero weights preserve symmetry among neurons. Initialization heuristics depend on activation and architecture. They are starting points, not guarantees.

## Further study and research extensions

Study orthogonal initialization, LSUV, residual scaling and dynamical isometry.

## Suggested study sequence

1. Read the parent module's overview and learning outcomes.
2. Work through this page's equations without skipping symbol definitions.
3. Solve the numerical example independently.
4. Implement the smallest version of the operation in NumPy.
5. Verify the same result with PyTorch where applicable.
6. Complete the parent module's related lesson pages.
7. Record questions, experiments and references in your learning notes.

## Completion checklist

- [ ] Explain the concept and its assumptions.
- [ ] Derive or interpret the main equation.
- [ ] Reproduce the worked example independently.
- [ ] Trace dimensions and tensor shapes.
- [ ] Implement or numerically verify the method.
- [ ] Explain at least one limitation and one extension.

> **Scope note:** Course-core labels identify material represented in the course coverage baseline. Foundation labels identify prerequisite mathematical or conceptual material. Advanced-extension labels identify material added to broaden the learning path; they should not be mistaken for a claim that the topic was explicitly taught in the course.
