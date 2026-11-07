# Module 22: Transfer Learning, Domain Adaptation and Foundation Models

**Curriculum part:** Specialized and Modern Deep Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Transfer learning reuses representations from a source task. Success depends on source-target similarity, labels, adaptation and deployment constraints.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 06–10, 11, 14 and 24.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

Feature extraction freezes a pretrained backbone and trains a task head; fine-tuning updates some or all pretrained weights. Parameter-efficient tuning adds small trainable components such as low-rank adapters. Domain adaptation handles source-target distribution differences. Covariate shift changes p(x), label shift changes p(y), and concept shift changes p(y|x); these assumptions require scrutiny. Foundation models are broad pretrained models, but scale does not guarantee factuality, fairness or robustness. Provenance, licenses, privacy and intended use matter.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
W'=W+BA
$$

Source risk `R_s=E_{P_s}[ℓ]` may differ from target risk `R_t=E_{P_t}[ℓ]`. LoRA uses `W'=W+BA`, often scaled by α/r, where A and B are low-rank trainable matrices.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

A pretrained image backbone may help a small plant-disease dataset. If target images come from different cameras, lighting or geography, domain shift can undermine apparent validation performance.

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

Compare from-scratch, frozen-backbone and fine-tuned baselines. Record checkpoint provenance, trainable parameter count, data split, compute and LoRA rank/target modules.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-22-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Fine-tuning every layer on tiny data can overfit. Benchmark contamination invalidates claims. Model licenses may restrict use. Domain adaptation fails if label semantics differ.

## 10. Advanced directions

Study LoRA/QLoRA, adapters, prompt tuning, test-time adaptation, continual learning, model merging and foundation-model evaluation.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-22-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-22-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-22-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-22-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.
- [Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Yosinski, J., et al. (2014). How transferable are features in deep neural networks? NeurIPS.
- Ganin, Y., et al. (2016). Domain-adversarial training of neural networks. *Journal of Machine Learning Research*, 17(59), 1–35.
- Hu, E. J., et al. (2022). LoRA: low-rank adaptation of large language models. ICLR.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-22-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
