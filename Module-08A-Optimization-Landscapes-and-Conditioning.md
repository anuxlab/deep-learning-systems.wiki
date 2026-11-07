# 08A — Optimization Landscapes: Convexity, Saddles, Plateaus and Conditioning

<sub>Focused study page · Parent: [[Module-08|Module 08]]</sub>

## Starting point

This focused chapter develops one part of **Deep Network Optimization and Loss Landscapes**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Interpret loss surfaces and understand why the geometry of an objective influences the speed and stability of training.

## Mathematical formulation

Convexity:
$$f(tx+(1-t)y)\leq tf(x)+(1-t)f(y),\quad t\in[0,1].$$

Second-order approximation:
$$L(\theta+\Delta)\approx L(\theta)+\nabla L^\top\Delta+
\frac12\Delta^\top H\Delta.$$

For positive-definite H, condition number:
$$\kappa(H)=\frac{\lambda_{max}(H)}{\lambda_{min}(H)}.$$

## Worked example and intuition

For L(x,y)=x squared + 100 y squared, curvature along y is much larger than along x. A step size suitable for x may oscillate along y; this is an ill-conditioned objective.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Loss landscape] --> B{Local geometry}
 B --> C[Convex basin]
 B --> D[Saddle]
 B --> E[Plateau]
 B --> F[Steep / ill-conditioned valley]
 C --> G[Choose optimizer and step size]
 D --> G
 E --> G
 F --> G
```

## Practical implementation and verification

Plot contour lines for convex quadratics with different condition numbers, a saddle and a non-convex function. Simulate gradient descent trajectories.

## Common misconceptions and failure modes

A saddle is not a local minimum. Non-convex does not mean every point is a bad local minimum. Neural-network loss geometry is high-dimensional and cannot be fully understood from a 2D cartoon.

## Further study and research extensions

Study Hessian spectra, sharpness, stochastic optimization dynamics and curvature-aware optimization.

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
