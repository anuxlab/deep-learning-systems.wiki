# 01B — Linear Algebra: Dot Products, Norms, Geometry and Subspaces

<sub>Focused study page · Parent: [[Module-01|Module 01]]</sub>

## Starting point

This focused chapter develops one part of **Linear Algebra, Vector Spaces and Tensor Mathematics**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand how linear models score examples, how distances and regularizers are measured, and how geometric structure affects learning.

## Mathematical formulation

Dot product and cosine similarity:
$$x^\top y=\sum_i x_i y_i,\qquad
\cos\theta=\frac{x^\top y}{\|x\|_2\|y\|_2}.$$

Norms:
$$\|x\|_1=\sum_i|x_i|,\qquad
\|x\|_2=\sqrt{\sum_i x_i^2}.$$

A hyperplane is $w^\top x+b=0$. Orthogonal projection onto a nonzero vector w is
$$\operatorname{proj}_w(x)=\frac{x^\top w}{w^\top w}w.$$

## Worked example and intuition

For x=(3,4), the L2 norm is 5 and the squared L2 norm is 25. For w=(1,1), the score w dot x is 7. A linear classifier predicts by comparing this score plus bias with a threshold.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Feature vector x] --> B[Dot product with w]
 B --> C[Scalar score]
 C --> D[Threshold / activation]
 E[Norm and geometry] --> F[Regularization and similarity]
```

## Practical implementation and verification

Compute dot products, L1/L2 norms, cosine similarity and projections by hand, then verify with NumPy. Plot a 2D hyperplane and identify which side each point belongs to.

## Common misconceptions and failure modes

Cosine similarity ignores vector magnitude. A norm is not a distance between two vectors until applied to their difference. Orthogonality means zero inner product, not necessarily statistical independence.

## Further study and research extensions

Explore Gram matrices, orthogonal bases, QR decomposition, conditioning, matrix norms and geometric interpretations of regularization.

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
