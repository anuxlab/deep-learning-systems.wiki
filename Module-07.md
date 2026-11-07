# Module 07: Feedforward Neural Networks and Backpropagation

**Curriculum part:** Learning and Optimization  
**Study level:** Intermediate  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

A feedforward network composes affine maps and nonlinear activations; backpropagation applies the chain rule in reverse computational order.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 01, 02, 05 and 06.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

For layer l, z(l)=W(l)a(l−1)+b(l), a(l)=φ(z(l)). The forward pass stores intermediate values. Backprop defines δ(l)=∂L/∂z(l); hidden errors are propagated through transposed weights and activation derivatives. Parameter gradients are outer products between the layer error and previous activation. Backprop computes derivatives; an optimizer performs parameter updates.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\frac{\partial L}{\partial W^{(l)}}=\delta^{(l)}(a^{(l-1)})^\top
$$

$δ(l)=((W(l+1))ᵀδ(l+1))⊙φ'(z(l))$; `∂L/∂W(l)=δ(l)(a(l−1))ᵀ`; `∂L/∂b(l)=δ(l)`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For a single neuron ŷ=wx+b and L=½(ŷ−y)², gradients are (ŷ−y)x and (ŷ−y). With x=2,w=1,b=0,y=5, gradients are −6 and −3.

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

Implement a two-layer MLP in NumPy with explicit caches and backward equations. Compare each parameter gradient with finite differences, then reproduce with PyTorch using identical weights.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-07-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Common errors include transposed matrices, wrong batch reduction, missing activation derivatives, stale gradients and in-place mutation of cached values. Use tiny deterministic float64 tests.

## 10. Advanced directions

Study vector-Jacobian products, custom autograd, gradient checkpointing, higher-order derivatives and distributed training.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-07-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-07-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-07-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-07-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 08: Deep Network Optimization and Loss Landscapes](Module-08) — see how this concept is used in a later architecture or research setting.
- [Module 11: Convolutional Neural Networks and Advanced CNN Architectures](Module-11) — see how this concept is used in a later architecture or research setting.
- [Module 12: Recurrent Neural Networks, LSTM and GRU](Module-12) — see how this concept is used in a later architecture or research setting.
- [Module 14: Transformer Architecture and Attention Mechanisms](Module-14) — see how this concept is used in a later architecture or research setting.
- [Module 16: Autoencoders and Representation Learning](Module-16) — see how this concept is used in a later architecture or research setting.
- [Module 18: Variational Autoencoders and Probabilistic Generative Models](Module-18) — see how this concept is used in a later architecture or research setting.
- [Module 19: Generative Adversarial Networks and Variants](Module-19) — see how this concept is used in a later architecture or research setting.
- [Module 20: Diffusion Models and Denoising Diffusion Probabilistic Models](Module-20) — see how this concept is used in a later architecture or research setting.
- [Module 21: Graph Neural Networks and Graph Convolutional Networks](Module-21) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. Chapter 6.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-07-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
