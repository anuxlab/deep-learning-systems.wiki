# 09B — BatchNorm, LayerNorm, GroupNorm, RMSNorm and Residual Connections

<sub>Focused study page · Parent: [[Module-09|Module 09]]</sub>

## Starting point

This focused chapter develops one part of **Weight Initialization, Normalization and Gradient Flow**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand which dimensions are normalized, how training and evaluation differ, and how residual paths support optimization in deep models.

## Mathematical formulation

Generic normalization:
$$\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad
y=\gamma\hat x+\beta.$$

Residual block:
$$y=F(x)+x.$$

If dimensions differ, a projection may be used: $y=F(x)+W_sx$.

## Worked example and intuition

LayerNorm on a token vector normalizes its feature dimensions independently for each token. BatchNorm estimates channel statistics across batch and spatial dimensions during training.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Layer input] --> B[Normalization]
 B --> C[Transformation F]
 C --> D[Residual addition]
 A --> D
 D --> E[Next layer]
```

## Practical implementation and verification

Print normalized means and variances for BatchNorm and LayerNorm on a small tensor. Compare train and eval modes and inspect running statistics.

## Common misconceptions and failure modes

BatchNorm and LayerNorm normalize different axes. BatchNorm behaviour can be unstable with very small batches. Residual addition requires compatible shapes.

## Further study and research extensions

Study pre-LN/post-LN Transformers, RMSNorm, GroupNorm, normalization-free networks and residual scaling.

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
