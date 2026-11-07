# Module 18: Variational Autoencoders and Probabilistic Generative Models

**Curriculum part:** Representation and Generative Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

VAEs combine neural representation learning with latent-variable probability models and optimize a tractable lower bound on log-likelihood.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 03, 06, 07 and 16.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

The model defines p(x,z)=p(z)p(x|z), but marginal likelihood integrates over latent z and is often intractable. The encoder q(z|x) approximates the posterior. Jensen's inequality gives the ELBO: expected reconstruction log-likelihood minus KL divergence to the prior. Reparameterization expresses z=μ+σ⊙ε, ε~N(0,I), allowing gradients through Gaussian sampling. Decoder likelihood determines the reconstruction term. β-VAE changes the KL weight and trades reconstruction against regularization.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\mathcal{L}_{\mathrm{ELBO}}=\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]-D_{\mathrm{KL}}(q_\phi(z|x)\|p(z))
$$

$ELBO=E_q[log pθ(x\midz)]−D_KL(qφ(z\midx)\mid\midp(z))$. For diagonal Gaussian q and standard normal p, KL=$½Σ(μ²+σ²−logσ²−1)$.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For one latent coordinate μ=0.5 and σ=1, KL to standard normal is ½(0.25+1−0−1)=0.125.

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

Implement a small VAE. Predict μ and log-variance, sample using reparameterization, and track reconstruction and KL separately. Generate samples from prior z, not only reconstructions.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-18-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

ELBO is a lower bound, not exact log-likelihood. Posterior collapse can occur when the decoder ignores z. Decoder variance assumptions affect reconstruction scaling.

## 10. Advanced directions

Study hierarchical VAEs, normalizing flows, discrete latents, IWAE, β-TCVAE and posterior-collapse remedies.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-18-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-18-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-18-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-18-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 19: Generative Adversarial Networks and Variants](Module-19) — see how this concept is used in a later architecture or research setting.
- [Module 20: Diffusion Models and Denoising Diffusion Probabilistic Models](Module-20) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. ICLR.
- Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). Stochastic backpropagation and approximate inference in deep generative models. ICML.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-18-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
