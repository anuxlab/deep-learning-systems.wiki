# Module 14: Transformer Architecture and Attention Mechanisms

**Curriculum part:** Core Neural Network Architectures  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Transformers replace recurrence with attention and position-wise feed-forward blocks, enabling parallel token processing and flexible context mixing.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 01–03, 05–10 and 13.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

Queries represent what a token seeks, keys represent matchable content, and values carry information to aggregate. Scaled dot-product attention forms query-key scores, applies a softmax over keys and combines values. Multi-head attention uses multiple learned projections. A Transformer block combines attention, feed-forward layers, residual paths and normalization. Encoder attention is bidirectional; decoder self-attention is causal; cross-attention connects decoder queries to encoder states. Without positional information, self-attention is permutation equivariant. Dense attention has quadratic sequence-length cost.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

`Attention(Q,K,V)=softmax(QKᵀ/√d_k)V`. Position-wise FFN: `W₂φ(W₁x+b₁)+b₂`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

With q=(1,0), keys (1,0),(0,1), values (2,0),(0,4), and d_k=2, scores are (0.707,0), softmax≈(0.67,0.33), context≈(1.34,1.32).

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

Implement single-head attention with explicit [B,H,T,d] shapes. Verify weights sum to one over keys. Add padding and causal masks separately; compare with a framework attention kernel.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-14-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Incorrect mask axes can leak future tokens. Attention weights are not class probabilities. Multi-head roles are not guaranteed interpretable. Standard dense attention is expensive for long sequences.

## 10. Advanced directions

Study FlashAttention, GQA/MQA, sparse and linear attention, KV caching, pre/post-norm blocks and mixture-of-experts.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-14-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-14-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-14-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-14-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 15: Positional Encoding and Modern Attention Variants](Module-15) — see how this concept is used in a later architecture or research setting.
- [Module 17: Self-Supervised, Contrastive and Metric Learning](Module-17) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Vaswani, A., et al. (2017). Attention is all you need. NeurIPS.
- Dao, T., et al. (2022). FlashAttention: fast and memory-efficient exact attention with IO-awareness. NeurIPS.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-14-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
