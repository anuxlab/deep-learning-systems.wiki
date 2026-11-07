[[Module-01|Module 01 home]] | [[Module-01-Lesson-02|← Previous lesson]] | [[Module-01-Lesson-04|Next lesson →]]

# Lesson 03: L1, L2 and Frobenius norms; distances, orthogonality and projections

**Parent module:** Module 01 — Linear Algebra, Vector Spaces and Tensor Mathematics  

## Introduction: L1, L2 and Frobenius norms; distances, orthogonality and projections

This lesson examines **L1, L2 and Frobenius norms; distances, orthogonality and projections** as a building block of linear algebra, vector spaces and tensor mathematics. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

Start by identifying the inputs, outputs, assumptions and dimensions involved. Work through a small example by hand before relying on a library implementation. When the topic involves learning, distinguish the model's forward computation from the objective and the parameter update; when it involves an architecture, trace the information flow and tensor shapes. Finally, consider when the method may fail and which later topics build on it.

## Learning purpose
Begin with the motivation and prerequisites introduced in the lesson-specific introduction. Identify the inputs, outputs and assumptions before studying the formal details.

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
Use the equations and mechanism described in the technical explanation below as a starting point. Define every symbol, check dimensions, and work through a small example that can be verified independently.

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
Use the module reference list to identify a textbook treatment or original paper. Record which claims are supported by the source and which observations come from your own implementation.


---

[[Module-01|Module 01 home]] | [[Module-01-Lesson-02|← Previous lesson]] | [[Module-01-Lesson-04|Next lesson →]]


## Focused technical explanation

### Concept and role

**L1, L2 and Frobenius norms; distances, orthogonality and projections** should be understood in relation to the central problem of Module 01: Linear algebra is the language used to represent data, parameters and transformations in neural networks. A vector may represent one example, a matrix a batch or a learned linear map, and a higher-order tensor a batch of images, sequences or feature maps. Shape discipline is not cosmetic: most implementation bugs in deep learning are dimension, broadcasting or layout errors.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

A dense layer for a batch of B examples is commonly written as

$$
Y = XW + \mathbf{1}b^\top,
\qquad X\in\mathbb{R}^{B\times d_{\mathrm{in}}},
\quad W\in\mathbb{R}^{d_{\mathrm{in}}\times d_{\mathrm{out}}}.
$$

The Euclidean norm and Frobenius norm are

$$
\|x\|_2 = \sqrt{\sum_i x_i^2},
\qquad
\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}.
$$

A rank-r approximation from the singular value decomposition is
$A=U\Sigma V^\top$ and $A_r=U_r\Sigma_rV_r^\top$.

### How to reason through the topic

Let a batch contain 32 vectors with 10 features and let a layer produce 4 outputs. Then X has shape (32, 10), W has shape (10, 4), and b has shape (4,). The result has shape (32, 4). A transpose error such as using W with shape (4, 10) should be caught before training.

### Practical verification

In NumPy, assert `X.shape[1] == W.shape[0]` before multiplication. In PyTorch, inspect `.shape`, `.dtype`, `.device`, and use `torch.testing.assert_close` to compare a hand calculation with the framework result.

### Misconceptions to avoid

Do not confuse a tensor's rank (number of axes) with matrix rank (dimension of its column space). Broadcasting can silently produce a valid but unintended shape. A transpose changes orientation; it is not a general substitute for reshaping. Eigenvectors are useful for square operators, while SVD applies to rectangular matrices as well.

### Exercises

1. Give a precise definition of **L1, L2 and Frobenius norms; distances, orthogonality and projections** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 01 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
