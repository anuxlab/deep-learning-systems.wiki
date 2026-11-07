# Module 15: Positional Encoding and Modern Attention Variants

**Curriculum part:** Core Neural Network Architectures  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Positional methods supply order or distance information that self-attention alone does not encode.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Module 14: scaled dot-product and multi-head attention.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

Absolute methods attach a vector to each position: learned embeddings are flexible; sinusoidal encodings use multiple frequencies. Relative methods encode displacement between query and key positions, sometimes through attention biases or relative key/value terms. RoPE rotates query/key coordinate pairs so their dot products depend on relative displacement. ALiBi adds distance-dependent biases to attention logits. These methods alter different parts of the model and their length extrapolation must be measured.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

`PE(pos,2i)=sin(pos/10000^(2i/d))`; `PE(pos,2i+1)=cos(pos/10000^(2i/d))`. Relative logits may use `q_iᵀk_j/√d+b_(i−j)`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For one sinusoidal frequency, advancing from p to p+Δ adds a phase shift determined by Δ. Dot products can therefore encode relative offsets even though vectors are assigned at absolute positions.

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

Plot positional vectors and frequency bands. Train at a fixed context length and evaluate longer contexts. Keep tokenizer, architecture and data fixed when comparing methods.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-15-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

A configured larger context does not ensure long-context retrieval. RoPE scaling variants change frequency behaviour and must be recorded. Relative-bias tables may bucket large distances.

## 10. Advanced directions

Study RoPE scaling, YaRN, XPos, T5 bias, DeBERTa disentangled attention, ALiBi and position interpolation.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-15-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-15-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-15-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-15-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 14: Transformer Architecture and Attention Mechanisms](Module-14) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Shaw, P., Uszkoreit, J., & Vaswani, A. (2018). Self-attention with relative position representations. NAACL.
- Su, J., et al. (2021). RoFormer: enhanced transformer with rotary position embedding. arXiv:2104.09864.
- Press, O., Smith, N. A., & Lewis, M. (2022). Train short, test long: attention with linear biases enables input length extrapolation. ICLR.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-15-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
