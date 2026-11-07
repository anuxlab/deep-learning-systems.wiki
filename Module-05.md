# Module 05: Activation Functions, Neural Network Units and Expressivity

**Curriculum part:** Mathematical and Theoretical Foundations  
**Study level:** Foundational  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Activations determine whether stacked layers can represent nonlinear functions and influence gradient flow.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Module 04: threshold units and linear decision boundaries; Module 02 for derivatives.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

A unit computes an affine pre-activation z=wᵀx+b and activation a=φ(z). A composition of affine maps is still affine, so depth without nonlinear activations cannot represent nonlinear decision boundaries. Sigmoid maps to (0,1), tanh to (−1,1), ReLU to nonnegative values, and Leaky ReLU retains a small negative slope. Sigmoid and tanh saturate at extreme inputs. Softmax maps logits to a categorical distribution. Universal approximation theorems are existence results for approximation on compact domains; they do not guarantee training success, small model size or generalization.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\operatorname{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

`σ(z)=1/(1+e^(−z))`, `σ'=σ(1−σ)`; $tanh'=1−tanh²$; $ReLU(z)=max(0,z)$. `softmax(zᵢ)=e^{zᵢ}/Σⱼe^{zⱼ}`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For logits (2,1,0), softmax is approximately (0.665,0.245,0.090). Adding 5 to all logits leaves the distribution unchanged. For target class 1, loss is −ln(0.665)≈0.408 nats.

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

Plot activations and derivatives. Compare activation and gradient statistics through depth. Pass logits directly to stable cross-entropy implementations; avoid applying softmax twice.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-05-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Softmax is appropriate for mutually exclusive classes, not automatically multi-label tasks. ReLU's derivative at zero follows an implementation convention. Universal approximation is not a training guarantee.

## 10. Advanced directions

Study GELU, SiLU, gated activations, Lipschitz properties, activation sparsity and activation-normalization interactions.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-05-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-05-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-05-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-05-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 06: Loss Functions, Gradient Descent and Empirical Risk Minimization](Module-06) — see how this concept is used in a later architecture or research setting.
- [Module 07: Feedforward Neural Networks and Backpropagation](Module-07) — see how this concept is used in a later architecture or research setting.
- [Module 11: Convolutional Neural Networks and Advanced CNN Architectures](Module-11) — see how this concept is used in a later architecture or research setting.
- [Module 12: Recurrent Neural Networks, LSTM and GRU](Module-12) — see how this concept is used in a later architecture or research setting.
- [Module 14: Transformer Architecture and Attention Mechanisms](Module-14) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS.
- Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. ICML.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-05-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
