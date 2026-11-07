# 06C — Batch, Stochastic and Mini-Batch Gradient Descent

<sub>Focused study page · Parent: [[Module-06|Module 06]]</sub>

## Starting point

This focused chapter develops one part of **Loss Functions, Gradient Descent and Empirical Risk Minimization**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand the data used per parameter update and how learning rate affects convergence, noise and computational efficiency.

## Mathematical formulation

Generic update:
$$\theta_{t+1}=\theta_t-\eta g_t.$$

Batch gradient:
$$g_t=\frac1N\sum_{i=1}^N\nabla_\theta\ell_i.$$

Mini-batch gradient for batch B:
$$g_t=\frac1{|B|}\sum_{i\in B}\nabla_\theta\ell_i.$$

## Worked example and intuition

For L(w)=0.5(w-2)^2 at w=0, gradient is -2. With learning rate 0.1, next w is 0.2. With learning rate 1.1, the update overshoots the minimizer to 2.2.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Training dataset] --> B{Samples per update}
 B --> C[Full batch]
 B --> D[One example: SGD]
 B --> E[Mini-batch]
 C --> F[Gradient]
 D --> F
 E --> F
 F --> G[Learning-rate-scaled update]
```

## Practical implementation and verification

Train a linear model with batch, stochastic and mini-batch gradients. Compare loss curves, gradient variance, updates per epoch and wall-clock time.

## Common misconceptions and failure modes

SGD is often used to mean both one-example and stochastic mini-batch training. Learning rate is not a fixed universal constant. Compare methods with consistent schedules and compute budgets.

## Further study and research extensions

Study learning-rate warmup, cosine decay, gradient noise scale and large-batch training.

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
