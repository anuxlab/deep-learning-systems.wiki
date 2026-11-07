# Module 17: Self-Supervised, Contrastive and Metric Learning

**Curriculum part:** Representation and Generative Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Self-supervised learning derives training signals from data structure; contrastive and metric objectives shape representation geometry.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 03, 06, 07, 10 and 14.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

Positive pairs may be two augmentations of one example; other examples provide negatives. InfoNCE compares positive similarity against a denominator of alternatives. Temperature controls distribution sharpness. Triplet loss uses anchor, positive and negative examples with a margin. False negatives occur when semantically similar examples are treated as negatives. Augmentation policy defines which transformations the representation is encouraged to ignore. Evaluate representations using linear probes, retrieval, clustering and fine-tuning.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\mathcal{L}_{i}=-\log\frac{\exp(\operatorname{sim}(z_i,z_i^+)/\tau)}{\sum_j\exp(\operatorname{sim}(z_i,z_j)/\tau)}
$$

`L_i=−log[exp(sim(z_i,z_i⁺)/τ)/Σ_j exp(sim(z_i,z_j)/τ)]`. Triplet loss=`max(0,d(a,p)−d(a,n)+m)`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

If an anchor's positive similarity is 0.8 and negatives are 0.2 and 0.1 at τ=0.1, the positive logit dominates. Lower temperature sharpens the distribution and emphasizes hard comparisons.

Use the example as a check on notation and implementation. Change one input at a time and verify how the output changes; this is often more informative than immediately moving to a large dataset.

## 7. Computational workflow

```mermaid
flowchart TD
    A[Define the problem and data] --> B[Identify mathematical objects]
    B --> C[Write equations and tensor shapes]
    C --> D[Work through a small numerical case]
    D --> E[Implement the operation]
    E --> F[Verify outputs and gradients]
    F --> G[Evaluate limitations and connect to later modules]
```

## 8. Implementation and verification

Create two independent views per image, normalize embeddings, compute pairwise similarity and verify positive indices. Evaluate frozen features with a linear probe and nearest-neighbour retrieval.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-17-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Exclude self-similarity from the denominator where appropriate. False negatives and batch size affect training. Augmentations may erase task-relevant information.

## 10. Advanced directions

Study SimCLR, MoCo, BYOL, SimSiam, DINO, masked autoencoding and CLIP-style image-text learning.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-17-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-17-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-17-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-17-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 22: Transfer Learning, Domain Adaptation and Foundation Models](Module-22) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.
- [Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Chen, T., et al. (2020). A simple framework for contrastive learning of visual representations. ICML.
- He, K., et al. (2020). Momentum contrast for unsupervised visual representation learning. CVPR.
- Grill, J.-B., et al. (2020). Bootstrap your own latent: a new approach to self-supervised learning. NeurIPS.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-17-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
