# 01A — Scalars, Vectors, Matrices and Tensors

<sub>Focused study page · Parent: [[Module-01|Module 01]]</sub>

## Starting point

This focused chapter develops one part of **Linear Algebra, Vector Spaces and Tensor Mathematics**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Build fluency with the objects used to represent examples, batches, parameters and intermediate activations. This page is deliberately practical: the reader should be able to determine the shape of every object in a neural-network computation.

## Mathematical formulation

A vector $x\in\mathbb R^d$ is an ordered list of d scalars. A matrix $X\in\mathbb R^{m\times n}$ has m rows and n columns. A tensor is a general multi-axis array.

For a batch of B examples with d features:
$$X\in\mathbb R^{B\times d}.$$

A dense layer with d input features and k output features is
$$Y=XW+\mathbf 1b^\top,$$
where $W\in\mathbb R^{d\times k}$, $b\in\mathbb R^k$ and $Y\in\mathbb R^{B\times k}$.

## Worked example and intuition

If B=32, d=10 and k=4, then X is (32,10), W is (10,4), b is (4,) and Y is (32,4). Each row of Y is the four-dimensional output for one example.

## Conceptual flowchart

```mermaid
flowchart LR
 A[One example: vector] --> B[Batch: matrix]
 B --> C[Layer transformation]
 C --> D[Feature tensor]
 D --> E[Next layer]
```

## Practical implementation and verification

Create arrays with NumPy and tensors with PyTorch. Print shape, rank/ndim, dtype, device and strides. Verify matrix multiplication and bias broadcasting. Deliberately transpose W and observe the shape error.

## Common misconceptions and failure modes

Tensor rank (number of axes) is not matrix rank (dimension of the column space). A reshape does not transpose axes. Broadcasting can silently create unintended dimensions; check shapes explicitly.

## Further study and research extensions

Study memory layout, contiguous tensors, sparse tensors, einsum notation, tensor contractions and batched matrix multiplication.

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
