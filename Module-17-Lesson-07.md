[[Module-17|Module 17 home]] | [[Module-17-Lesson-06|← Previous lesson]] | [[Module-17-Lesson-08|Next lesson →]]

# Lesson 07: Triplet loss, anchor/positive/negative and margin

**Parent module:** Module 17 — Self-Supervised, Contrastive and Metric Learning  

## Introduction: Triplet loss, anchor/positive/negative and margin

This lesson examines **Triplet loss, anchor/positive/negative and margin** as a building block of self-supervised, contrastive and metric learning. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

Start by identifying the inputs, outputs, assumptions and dimensions involved. Work through a small example by hand before relying on a library implementation. When the topic involves learning, distinguish the model's forward computation from the objective and the parameter update; when it involves an architecture, trace the information flow and tensor shapes. Finally, consider when the method may fail and which later topics build on it.

## Learning purpose
Begin with the motivation and prerequisites introduced in the lesson-specific introduction. Identify the inputs, outputs and assumptions before studying the formal details.

## What to learn
- Precise definition and terminology.
- Motivation: what problem does this concept address?
- Assumptions and where the concept applies.
- Mathematical formulation, with every symbol defined.
- Tensor shapes and computational interpretation, where relevant.
- A small worked example.
- Common misconceptions and failure cases.
- Connections to earlier and later lessons.

## Mathematical treatment
Use the equations and mechanism described in the technical explanation below as a starting point. Define every symbol, check dimensions, and work through a small example that can be verified independently.

## Implementation and verification
Where applicable:
- Build a minimal NumPy implementation.
- Reproduce the operation in PyTorch.
- Test shapes, boundary cases and numerical stability.
- Compare outputs or gradients against an independent calculation.

## Check your understanding
1. State the concept in your own words.
2. What assumptions does it make?
3. How does it connect to the other lessons in this module?
4. What would fail if one of its assumptions were violated?

## Further study
Use the module reference list to identify a textbook treatment or original paper. Record which claims are supported by the source and which observations come from your own implementation.


---

[[Module-17|Module 17 home]] | [[Module-17-Lesson-06|← Previous lesson]] | [[Module-17-Lesson-08|Next lesson →]]


## Focused technical explanation

### Concept and role

**Triplet loss, anchor/positive/negative and margin** should be understood in relation to the central problem of Module 17: Self-supervised learning creates training targets from the data itself. Contrastive learning pulls representations of related views together and separates unrelated examples; metric learning shapes distances to support retrieval, clustering or verification.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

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

### How to reason through the topic

A positive pair should have higher similarity than negatives by a margin controlled by temperature tau. Lower tau sharpens the softmax distribution and increases sensitivity to hard negatives.

### Practical verification

Create two stochastic views per image, normalize embeddings, compute pairwise similarities and implement InfoNCE. Check that positive indices and negative masks are correct.

### Misconceptions to avoid

False negatives can push semantically similar examples apart. Augmentation choice defines what invariances the representation learns. Large batches change the negative set and can affect comparisons.

### Exercises

1. Give a precise definition of **Triplet loss, anchor/positive/negative and margin** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 17 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
