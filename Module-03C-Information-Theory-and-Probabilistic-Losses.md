# 03C — Entropy, Cross-Entropy, KL Divergence and Mutual Information

<sub>Focused study page · Parent: [[Module-03|Module 03]]</sub>

## Starting point

This focused chapter develops one part of **Probability, Statistics and Information Theory**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Connect information theory directly to classification losses, language modelling and variational generative learning.

## Mathematical formulation

Entropy:
$$H(P)=-\sum_x p(x)\log p(x).$$

Cross-entropy:
$$H(P,Q)=-\sum_xp(x)\log q(x).$$

KL divergence:
$$D_{KL}(P\|Q)=\sum_xp(x)\log\frac{p(x)}{q(x)}.$$

Mutual information:
$$I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}.$$

## Worked example and intuition

For a true binary label 1 and predicted probability q=0.8, negative log-likelihood is -log(0.8), approximately 0.223. If q=0.2, the loss is approximately 1.609.

## Conceptual flowchart

```mermaid
flowchart TD
 A[True distribution P] --> B[Entropy H(P)]
 A --> C[Cross entropy H(P,Q)]
 D[Model distribution Q] --> C
 C --> E[KL divergence relationship]
 E --> F[Classification / variational objectives]
```

## Practical implementation and verification

Calculate entropy and cross-entropy for small categorical distributions. Verify numerically that KL is nonnegative and generally asymmetric.

## Common misconceptions and failure modes

KL divergence is not a metric because it is asymmetric and need not satisfy triangle inequality. Log base changes units. Probabilities must be normalized.

## Further study and research extensions

Study Jensen's inequality, variational bounds, mutual-information objectives and information bottleneck methods.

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
