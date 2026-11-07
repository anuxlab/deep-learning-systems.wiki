# 02B — Partial Derivatives, Gradients, Jacobians and Hessians

<sub>Focused study page · Parent: [[Module-02|Module 02]]</sub>

## Starting point

This focused chapter develops one part of **Calculus, Multivariable Calculus and Matrix Differentiation**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Move from scalar calculus to functions with many inputs and outputs. These objects describe parameter sensitivity and curvature in neural networks.

## Mathematical formulation

For $f:\mathbb R^n\to\mathbb R$, the gradient is
$$\nabla f(x)=\left[\frac{\partial f}{\partial x_1},\ldots,
\frac{\partial f}{\partial x_n}\right]^\top.$$

For $f:\mathbb R^n\to\mathbb R^m$, the Jacobian is
$$J_{ij}=\frac{\partial f_i}{\partial x_j}.$$

The Hessian is $H_{ij}=\partial^2 f/\partial x_i\partial x_j$.

## Worked example and intuition

For f(x,y)=x squared + 3y squared, gradient is (2x,6y) and Hessian is diagonal with entries 2 and 6. At (1,2), gradient is (2,12).

## Conceptual flowchart

```mermaid
flowchart TD
 A[Scalar input vector] --> B[Vector-valued function]
 B --> C[Jacobian: first-order sensitivities]
 A --> D[Scalar objective]
 D --> E[Gradient]
 D --> F[Hessian: curvature]
```

## Practical implementation and verification

Compute gradients and Hessians for quadratic functions. Check Jacobian shapes for vector-valued functions and compare with PyTorch autograd.

## Common misconceptions and failure modes

Write down derivative shapes before multiplying Jacobians. Row-gradient and column-gradient conventions differ. The Hessian is expensive to form explicitly for large models.

## Further study and research extensions

Study Hessian-vector products, Gauss-Newton matrices, Fisher information and curvature approximations.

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
