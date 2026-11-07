# 01C — Rank, Eigenvalues, SVD and Tensor Operations

<sub>Focused study page · Parent: [[Module-01|Module 01]]</sub>

## Starting point

This focused chapter develops one part of **Linear Algebra, Vector Spaces and Tensor Mathematics**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Connect matrix structure to dimensionality reduction, stability, low-rank learning and modern parameter-efficient methods.

## Mathematical formulation

Rank is the dimension of the column space. For a square matrix, eigenpairs satisfy
$$Av=\lambda v.$$

Singular value decomposition:
$$A=U\Sigma V^\top.$$

The best rank-r approximation in Frobenius norm is
$$A_r=U_r\Sigma_rV_r^\top.$$

For tensors, contraction generalizes matrix multiplication by summing over selected shared indices.

## Worked example and intuition

A matrix with singular values 8, 2 and 0.1 has most of its energy in the first two directions. A rank-2 approximation discards the weakest singular direction; quantify the discarded squared Frobenius energy as 0.1 squared.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Matrix A] --> B[Decompose with SVD]
 B --> C[Singular values]
 C --> D[Choose rank r]
 D --> E[Low-rank approximation]
 E --> F[Compression / representation]
```

## Practical implementation and verification

Use NumPy `linalg.svd`, reconstruct A from U Sigma V-transpose, and measure reconstruction error for different ranks. Verify tensor contractions with `einsum` on tiny arrays.

## Common misconceptions and failure modes

Eigenvalues and singular values are not interchangeable. SVD works for rectangular matrices. Truncating rank is an approximation and can remove task-relevant information.

## Further study and research extensions

Study PCA, spectral methods, low-rank adapters, matrix factorization, tensor decompositions and spectral norms.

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
