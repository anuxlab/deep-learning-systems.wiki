# Module 16: Autoencoders and Representation Learning

**Curriculum part:** Representation and Generative Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Autoencoders learn representations by reconstructing inputs through a latent code. Reconstruction quality alone does not guarantee semantic usefulness.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 03, 05–10 and 11 where image examples are used.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

An encoder maps x to z and a decoder maps z to x-hat. Undercomplete models use a smaller latent dimension; overcomplete models need constraints to avoid identity mapping. Denoising autoencoders corrupt input but reconstruct clean targets. Sparse autoencoders penalize activation to encourage selective features. Tied weights constrain decoder weights to the transpose of encoder weights. A linear bottleneck autoencoder with squared error can recover a principal subspace under suitable conditions, while nonlinear autoencoders learn nonlinear representations.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\mathcal{L}_{\mathrm{recon}}=\|x-\hat{x}\|_2^2
$$

$z=fθ(x)$, $x̂=gφ(z)$. MSE=$\mid\midx−x̂\mid\mid²$; denoising objective `E[ℓ(x,g(f(x̃)))]`; sparsity may use $λ\mid\midz\mid\mid₁$.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

If four-dimensional inputs lie near a two-dimensional subspace, a two-dimensional bottleneck can reconstruct them well. If important variation lies outside that subspace, reconstruction error rises.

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

Train an undercomplete autoencoder on normalized MNIST. Compare clean and denoising reconstruction. Evaluate latent features with a separate downstream task rather than relying only on reconstruction loss.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-16-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Overcomplete models can learn identity. BCE assumes Bernoulli-like targets and suitable scaling. Latent coordinates are non-identifiable and need not be smooth.

## 10. Advanced directions

Study contractive/sparse autoencoders, masked autoencoders, VQ-VAE and links to score matching.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-16-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-16-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-16-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-16-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 17: Self-Supervised, Contrastive and Metric Learning](Module-17) — see how this concept is used in a later architecture or research setting.
- [Module 18: Variational Autoencoders and Probabilistic Generative Models](Module-18) — see how this concept is used in a later architecture or research setting.
- [Module 19: Generative Adversarial Networks and Variants](Module-19) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.
- Vincent, P., et al. (2008). Extracting and composing robust features with denoising autoencoders. ICML.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-16-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
