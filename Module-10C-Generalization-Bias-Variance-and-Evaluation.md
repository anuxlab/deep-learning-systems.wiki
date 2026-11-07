# 10C — Generalization, Bias–Variance, Data Leakage and Double Descent

<sub>Focused study page · Parent: [[Module-10|Module 10]]</sub>

## Starting point

This focused chapter develops one part of **Regularization, Generalization and Learning Theory**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand why training performance can differ from unseen-data performance and how model capacity, data splits and evaluation design affect conclusions.

## Mathematical formulation

Generalization gap:
$$G=R_{test}-R_{train}.$$

Bias-variance decomposition for squared-error prediction:
$$\mathbb E[(\hat f(x)-f(x))^2]
=\operatorname{Bias}[\hat f(x)]^2+
\operatorname{Var}[\hat f(x)]+\sigma^2.$$

Empirical risk is not a guarantee of low test risk.

## Worked example and intuition

A model with low training error and high validation error suggests overfitting or distribution mismatch. A model with high training and validation error may be underfitting, poorly optimized or using insufficient features.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Dataset and target population] --> B[Leakage-safe split]
 B --> C[Train]
 B --> D[Validation]
 B --> E[Test]
 C --> F[Fit model]
 D --> G[Select model / hyperparameters]
 G --> F
 F --> H[Freeze model]
 H --> E
 E --> I[Final estimate]
```

## Practical implementation and verification

Create train/validation/test splits and demonstrate leakage with duplicated records. Plot learning curves and compare model capacity. Report confidence intervals or seed variability.

## Common misconceptions and failure modes

Repeatedly selecting models on the test set leaks test information. Bias–variance is a useful conceptual decomposition, but real deep-learning error can include distribution shift and optimization effects.

## Further study and research extensions

Study VC dimension, PAC learning, PAC-Bayes, algorithmic stability, double descent and out-of-distribution generalization.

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
