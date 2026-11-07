# 02C — Computational Graphs, Automatic Differentiation and Gradient Checks

<sub>Focused study page · Parent: [[Module-02|Module 02]]</sub>

## Starting point

This focused chapter develops one part of **Calculus, Multivariable Calculus and Matrix Differentiation**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand how deep-learning frameworks compute exact derivatives of implemented operations without manually expanding every symbolic derivative.

## Mathematical formulation

For a composition $z=f(y)$ and $y=g(x)$:
$$\frac{dz}{dx}=\frac{dz}{dy}\frac{dy}{dx}.$$

A centered finite-difference approximation is
$$
\frac{\partial L}{\partial\theta_i}\approx
\frac{L(\theta+h e_i)-L(\theta-h e_i)}{2h}.
$$

Reverse-mode autodiff efficiently computes vector-Jacobian products for scalar losses.

## Worked example and intuition

For L(w)=w cubed at w=2, analytic derivative is 12. With h=0.001, centered finite differences should be close to 12, up to floating-point and truncation error.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Forward operations] --> B[Build computation graph]
 B --> C[Compute scalar loss]
 C --> D[Backward traversal]
 D --> E[Accumulate parameter gradients]
 E --> F[Optimizer update]
```

## Practical implementation and verification

Implement a tiny scalar computational graph; compare NumPy finite differences with PyTorch `.backward()`. Use float64 for gradient checks and avoid nondifferentiable points.

## Common misconceptions and failure modes

Autodiff differentiates the code that ran. Detached tensors, in-place operations and incorrect reductions can produce missing or unintended gradients.

## Further study and research extensions

Study forward-mode autodiff, reverse-mode autodiff, JVP/VJP, checkpointing and implicit differentiation.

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
