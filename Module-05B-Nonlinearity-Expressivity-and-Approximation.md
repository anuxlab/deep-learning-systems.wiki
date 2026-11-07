# 05B — Nonlinearity, Decision Regions, Universal Approximation and Depth

<sub>Focused study page · Parent: [[Module-05|Module 05]]</sub>

## Starting point

This focused chapter develops one part of **Activation Functions, Neural Network Units and Expressivity**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Explain why non-linearity is essential, how hidden layers build decision regions and what universal approximation results do and do not guarantee.

## Mathematical formulation

A composition of affine maps without nonlinearity remains affine:
$$W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2).$$

With a nonlinear activation:
$$f(x)=W_2\phi(W_1x+b_1)+b_2,$$
which can represent nonlinear decision boundaries.

## Worked example and intuition

Show that two affine layers collapse to one affine map by multiplying matrices. Then insert ReLU and use a one-dimensional example to construct a piecewise-linear function with a bend.

## Conceptual flowchart

```mermaid
flowchart LR
 A[Input space] --> B[Hidden linear transform]
 B --> C[Nonlinear activation]
 C --> D[New representation]
 D --> E[Output decision regions]
```

## Practical implementation and verification

Implement a small MLP for XOR. Plot hidden activations and decision regions. Compare shallow-wide and deep-narrow networks under a controlled parameter budget.

## Common misconceptions and failure modes

Universal approximation theorems are existence results under specific assumptions; they do not guarantee easy optimization, small sample complexity or efficient representation.

## Further study and research extensions

Study depth separation, approximation rates, VC dimension and expressivity of ReLU networks.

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
