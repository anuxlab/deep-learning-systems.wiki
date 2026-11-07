# Module 17: Self-Supervised, Contrastive and Metric Learning

**Level:** Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Self-supervised learning creates supervisory signals from the data itself, reducing dependence on manual labels. Contrastive objectives shape an embedding space by bringing related views together and separating unrelated examples. Sampling strategy and augmentation strongly affect what is learned.

### How the ideas develop

Define positive and negative pairs, similarity functions and temperature-scaled objectives. Compare contrastive and triplet losses, inspect batch composition, and discuss false negatives and representation collapse. Evaluate embeddings with retrieval or linear-probe tasks.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain self-generated supervision.
- Derive a contrastive objective.
- Explain positives, negatives and temperature.

## Prerequisites and connections

Modules 03, 06, 10 and 16 provide information theory, objectives, regularization and representation-learning foundations.

**Useful background**
- [[Module-03|Module 03: Information Theory]]
- [[Module-06|Module 06: Loss Functions]]
- [[Module-10|Module 10: Regularization]]
- [[Module-16|Module 16: Autoencoders]]

**Where these ideas are used next**
- [[Module-22|Module 22: Transfer Learning]]
- [[Module-23|Module 23: Foundation Models and LLMs]]
- [[Module-24|Module 24: Evaluation]]

## Navigation
- [[Module-17-Lesson-Map|Lesson Map]]
- [[Module-17-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-17-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-17-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-17-Research-Extensions|Research Extensions]]
- [[Module-17-self-supervised-contrastive-metric-learning|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-17-Lesson-01|Supervised, unsupervised and self-supervised distinctions]]
2. [[Module-17-Lesson-02|Pretext tasks and proxy objectives]]
3. [[Module-17-Lesson-03|Positive/negative pairs and similarity functions]]
4. [[Module-17-Lesson-04|Embedding normalization and temperature]]
5. [[Module-17-Lesson-05|Contrastive loss and InfoNCE]]
6. [[Module-17-Lesson-06|Siamese/twin-tower networks]]
7. [[Module-17-Lesson-07|Triplet loss, anchor/positive/negative and margin]]
8. [[Module-17-Lesson-08|SimCLR and MoCo mechanisms]]
9. [[Module-17-Lesson-09|Linear-probe and kNN-probe evaluation]]

## How to complete this module
1. Study the lessons in prerequisite order.
2. Write a notation sheet and derive central equations.
3. Solve at least one hand-worked example per major mechanism.
4. Implement core operations where appropriate.
5. Verify outputs and gradients.
6. Complete conceptual and coding exercises.
7. Record limitations and research extensions.

## Completion status
- [ ] Conceptual understanding
- [ ] Mathematical derivations
- [ ] Worked numerical examples
- [ ] NumPy implementation (where applicable)
- [ ] PyTorch implementation (where applicable)
- [ ] Tests and numerical verification
- [ ] Experiments and interpretation
- [ ] Revision and self-assessment


## Focused learning reference

- [[Module-17A-Contrastive-and-Metric-Learning|17A — Contrastive Learning and Metric Learning Objectives]]

## Technical chapter

### 1. Why this area matters

Self-supervised learning creates training targets from the data itself. Contrastive learning pulls representations of related views together and separates unrelated examples; metric learning shapes distances to support retrieval, clustering or verification.

### 2. Core mathematical formulation

A common InfoNCE loss for anchor i and positive j is
$$
L_i=-\log
\frac{\exp(\operatorname{sim}(z_i,z_j)/\tau)}
{\sum_{k\ne i}\exp(\operatorname{sim}(z_i,z_k)/\tau)}.
$$

Triplet loss:
$$
L=\max(0,d(a,p)-d(a,n)+m).
$$

### 3. Worked reasoning example

A positive pair should have higher similarity than negatives by a margin controlled by temperature tau. Lower tau sharpens the softmax distribution and increases sensitivity to hard negatives.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Unlabelled example] --> B[Augmentation view 1]
  A --> C[Augmentation view 2]
  B --> D[Shared encoder]
  C --> D
  D --> E[Projection head]
  E --> F[Contrastive objective]
  F --> G[Transfer representation]
```

### 5. Implementation and verification

Create two stochastic views per image, normalize embeddings, compute pairwise similarities and implement InfoNCE. Check that positive indices and negative masks are correct.

### 6. Common failure modes and misconceptions

False negatives can push semantically similar examples apart. Augmentation choice defines what invariances the representation learns. Large batches change the negative set and can affect comparisons.

### 7. Advanced and research directions

Study SimCLR, MoCo, BYOL, SimSiam, DINO, masked prediction, hard-negative mining and supervised contrastive learning.

### 8. Suggested practical assignment

1. Reproduce the smallest mathematical example by hand.
2. Implement the central operation using NumPy.
3. Implement the same operation using PyTorch.
4. Compare outputs and gradients with numerical tolerances.
5. Change one assumption or hyperparameter and document what changes.
6. Record environment, random seed, data split, compute budget and limitations.

### 9. Completion criteria

- [ ] Explain the motivation and assumptions without notes.
- [ ] Derive the principal equations and define every symbol.
- [ ] Complete at least one worked numerical example.
- [ ] Trace tensor shapes through the computation.
- [ ] Implement and test the central mechanism.
- [ ] Explain at least two failure modes.
- [ ] Read one primary paper and summarize its contribution and limitations.


> **Content status:** This page now contains a technical chapter and a practical learning specification. The linked lesson pages provide focused subtopic treatment; experiments are not claimed complete until their result logs are added.
