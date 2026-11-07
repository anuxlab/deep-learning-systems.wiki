# 06B — Empirical Risk, Population Risk, Likelihood and ERM

<sub>Focused study page · Parent: [[Module-06|Module 06]]</sub>

## Starting point

This focused chapter develops one part of **Loss Functions, Gradient Descent and Empirical Risk Minimization**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Connect per-example losses to the overall training objective and distinguish optimization on a finite dataset from the true data-generating distribution.

## Mathematical formulation

Population risk:
$$R(\theta)=\mathbb E_{(x,y)\sim P}[\ell(f_\theta(x),y)].$$

Empirical risk:
$$\hat R_N(\theta)=\frac1N\sum_{i=1}^N\ell(f_\theta(x_i),y_i).$$

Empirical risk minimization:
$$\hat\theta=\arg\min_\theta\hat R_N(\theta).$$

## Worked example and intuition

For three examples with losses 0.2, 0.5 and 1.1, mean empirical risk is 0.6. The value estimates population risk but varies with the sampled dataset.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Unknown population P] --> B[Sample training dataset]
 B --> C[Compute empirical loss]
 C --> D[Minimize empirical risk]
 D --> E[Evaluate on unseen data]
 E --> F[Estimate generalization]
```

## Practical implementation and verification

Implement mean and sum reductions. Compare estimates across random samples from a known synthetic distribution. Explain how sample size changes variability.

## Common misconceptions and failure modes

Training risk is not population risk. Minimizing empirical risk can overfit. Test data should not be repeatedly used to tune the model.

## Further study and research extensions

Study regularized ERM, statistical learning theory, PAC learning, PAC-Bayes and distributionally robust optimization.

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
