# 10A — Regularization: L1, L2, Weight Decay, Dropout and Stochastic Depth

<sub>Focused study page · Parent: [[Module-10|Module 10]]</sub>

## Starting point

This focused chapter develops one part of **Regularization, Generalization and Learning Theory**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand explicit penalties and stochastic training methods that discourage overly specialized solutions.

## Mathematical formulation

Regularized objective:
$$L_{total}=L_{data}+\lambda\Omega(\theta).$$

L1 and L2:
$$\Omega_1(\theta)=\|\theta\|_1,\qquad
\Omega_2(\theta)=\frac12\|\theta\|_2^2.$$

In inverted dropout, retained activations are scaled by $1/(1-p)$ during training.

## Worked example and intuition

L2 penalizes large coefficients smoothly; L1 can encourage exact zeros under suitable optimization. Increasing lambda usually increases regularization strength but may cause underfitting.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Training objective] --> B[Data loss]
 A --> C[Regularization]
 C --> D[L1 / L2 / weight decay]
 C --> E[Dropout / stochastic depth]
 B --> F[Total training signal]
 D --> F
 E --> F
```

## Practical implementation and verification

Compare unregularized, L1, L2, dropout and weight-decay models. Track train and validation loss and parameter norms.

## Common misconceptions and failure modes

AdamW decouples weight decay. Dropout is usually disabled at inference. Regularization is not a substitute for correct data splitting.

## Further study and research extensions

Study structured sparsity, group lasso, stochastic depth, path dropout and implicit regularization.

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
