# 10B — Data Augmentation, Label Smoothing, Mixup, CutMix and Ensembles

<sub>Focused study page · Parent: [[Module-10|Module 10]]</sub>

## Starting point

This focused chapter develops one part of **Regularization, Generalization and Learning Theory**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Learn how data transformations and target smoothing alter the effective training distribution and encourage robustness.

## Mathematical formulation

Mixup:
$$\tilde x=\lambda x_i+(1-\lambda)x_j,$$
$$\tilde y=\lambda y_i+(1-\lambda)y_j.$$

Label smoothing for K classes:
$$q_k=(1-\epsilon)\mathbb 1[k=y]+\frac{\epsilon}{K}.$$

## Worked example and intuition

Mix two examples with lambda=0.7. The synthetic input is 70% of one example and 30% of the other; the target distribution is mixed by the same weights.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Training example] --> B{Augmentation strategy}
 B --> C[Geometric / colour / noise]
 B --> D[Mixup / CutMix]
 B --> E[Label smoothing]
 C --> F[Train model]
 D --> F
 E --> F
 F --> G[Evaluate on untouched data]
```

## Practical implementation and verification

Compare baseline and augmented training with fixed validation/test sets. Visualize augmented samples and verify labels remain semantically valid.

## Common misconceptions and failure modes

Augmentation can change labels or remove critical features. Do not augment validation/test data unless the evaluation protocol explicitly requires test-time augmentation.

## Further study and research extensions

Study RandAugment, AutoAugment, AugMix, Cutout, adversarial augmentation and test-time augmentation.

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
