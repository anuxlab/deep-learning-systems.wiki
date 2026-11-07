# Module 20: Diffusion Models and Denoising Diffusion Probabilistic Models

**Curriculum part:** Representation and Generative Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Diffusion models learn to reverse gradual Gaussian corruption. Training predicts noise or another parameterization at sampled timesteps.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 02, 03, 07, 09, 11 and 14.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

The forward process adds Gaussian noise with schedule β_t; α_t=1−β_t and α-bar is the cumulative product. A closed-form marginal permits sampling x_t directly from x_0. The reverse model learns to denoise one step at a time and is conditioned on timestep embeddings. A common U-Net has down/up paths, skip connections and attention at selected resolutions. Linear and cosine schedules distribute corruption differently. EMA can stabilize sampling. DDPM sampling is stochastic; DDIM and related methods can reduce steps. Latent diffusion performs the process in a compressed representation.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I)
$$

$q(x_t\midx_0)=N(√ᾱ_t x_0,(1−ᾱ_t)I)$, so $x_t=√ᾱ_t x_0+√(1−ᾱ_t)ε$. Noise objective $E[\mid\midε−εθ(x_t,t)\mid\mid²]$.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

If α-bar at t is 0.25, x_t=0.5x_0+√0.75 ε. Signal amplitude is halved while noise standard deviation is about 0.866 per normalized coordinate.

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

First visualize forward corruption across timesteps. Then train a small time-conditioned U-Net. Track held-out noise-prediction loss, save EMA checkpoints and use a consistent schedule at sampling.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-20-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Do not confuse β_t, α_t and α-bar. Forward process is fixed; reverse model is approximate. Low noise loss alone does not prove perceptual quality. Sampling quality depends on schedule, steps and guidance.

## 10. Advanced directions

Study DDIM, score SDEs, classifier-free guidance, latent diffusion, consistency models, flow matching and rectified flows.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-20-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-20-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-20-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-20-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.
- [Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS.
- Song, Y., et al. (2021). Score-based generative modeling through stochastic differential equations. ICLR.
- Rombach, R., et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-20-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
