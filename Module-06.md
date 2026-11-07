# Module 06: Loss Functions, Gradient Descent and Empirical Risk Minimization

**Curriculum part:** Learning and Optimization  
**Study level:** Intermediate  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Loss functions convert prediction error into an objective; empirical risk minimization specifies what training optimizes.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 02, 03 and 05: derivatives, probability and activation functions.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

Let fθ(x) predict and ℓ measure error. Empirical risk averages losses over observed examples; population risk is the expectation over the unknown data distribution. MSE penalizes large residuals quadratically; MAE is more robust to outliers but non-smooth at zero; Huber combines both. Binary cross-entropy is Bernoulli negative log-likelihood; categorical cross-entropy is categorical negative log-likelihood. Batch GD uses all examples, SGD one example and mini-batch SGD a subset. The learning rate controls update scale. Validation supports model selection; test data must remain untouched until final evaluation.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\widehat{R}(\theta)=\frac{1}{n}\sum_{i=1}^{n}\ell(f_\theta(x_i),y_i)
$$

`R̂(θ)=1/n Σᵢℓ(fθ(xᵢ),yᵢ)`. MSE=`1/n Σ(ŷ−y)²`; MAE=`1/n Σ|ŷ−y|`; BCE=`−[y log p+(1−y)log(1−p)]`. Update: `θ←θ−ηg`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For targets (2,4) and predictions (1,5), residuals are (−1,1), so MSE=1 and MAE=1. For a positive target predicted with p=0.8, BCE=−ln(0.8)≈0.223.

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

Derive gradients for MSE and BCE; compare batch and mini-batch updates; sweep learning rates; establish train/validation/test splits; use logits-based classification losses.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-06-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

A lower training loss does not guarantee test performance. Summed versus averaged losses change gradient scale. Class imbalance may require weighting. Repeated test-set tuning leaks information.

## 10. Advanced directions

Study focal loss, label smoothing, robust objectives, distributionally robust optimization and bilevel hyperparameter selection.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-06-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-06-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-06-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-06-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 07: Feedforward Neural Networks and Backpropagation](Module-07) — see how this concept is used in a later architecture or research setting.
- [Module 08: Deep Network Optimization and Loss Landscapes](Module-08) — see how this concept is used in a later architecture or research setting.
- [Module 10: Regularization, Generalization and Learning Theory](Module-10) — see how this concept is used in a later architecture or research setting.
- [Module 16: Autoencoders and Representation Learning](Module-16) — see how this concept is used in a later architecture or research setting.
- [Module 18: Variational Autoencoders and Probabilistic Generative Models](Module-18) — see how this concept is used in a later architecture or research setting.
- [Module 19: Generative Adversarial Networks and Variants](Module-19) — see how this concept is used in a later architecture or research setting.
- [Module 20: Diffusion Models and Denoising Diffusion Probabilistic Models](Module-20) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. Chapters 5–8.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-06-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
