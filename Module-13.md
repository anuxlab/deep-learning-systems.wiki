# Module 13: Sequence-to-Sequence Learning and Attention Mechanisms

**Curriculum part:** Core Neural Network Architectures  
**Study level:** Intermediate  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

Encoder–decoder models map one sequence to another; attention removes the fixed-vector bottleneck by allowing access to different encoder states at each output step.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 07 and 12; probability from Module 03.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

The encoder creates source representations; the decoder generates target tokens autoregressively. Early models compressed the source into a single context vector. Attention scores decoder state against encoder states, normalizes scores and forms a weighted context. Additive attention uses a learned scoring network; dot-product attention uses inner products. Teacher forcing supplies gold previous tokens during training, whereas inference consumes generated tokens. Greedy decoding selects locally best tokens; beam search maintains multiple partial sequences.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
c_t=\sum_i \alpha_{t,i}h_i,\qquad \sum_i\alpha_{t,i}=1
$$

`e_(t,i)=score(s_(t−1),h_i)`, `α_(t,i)=softmax_i(e_(t,i))`, `c_t=Σ_i α_(t,i)h_i`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

If attention weights over three encoder states are (0.1,0.7,0.2), context is 0.1h₁+0.7h₂+0.2h₃. The second state contributes most to that context; weights alone do not prove causal explanation.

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

Implement additive attention on a toy translation or sequence reversal task. Verify weights sum to one over valid source positions. Compare fixed-context and attention models; inspect decoding errors by sequence length.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-13-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Attention weights are not automatically faithful explanations. Teacher forcing differs from inference. Beam search needs appropriate length handling. Padding positions must be masked.

## 10. Advanced directions

Study coverage, monotonic/local attention, scheduled sampling and non-autoregressive translation.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-13-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-13-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-13-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-13-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 14: Transformer Architecture and Attention Mechanisms](Module-14) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. NeurIPS.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-13-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
