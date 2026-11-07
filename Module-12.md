# Module 12: Recurrent Neural Networks, LSTM and GRU

**Curriculum part:** Core Neural Network Architectures  
**Study level:** Intermediate  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

RNNs reuse a transition across time; hidden states summarize sequence context. BPTT differentiates through the unrolled temporal computation.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 01, 02, 05–10; sequence-data basics.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

A vanilla RNN updates hidden state from current input and previous state. Architectures include many-to-one, one-to-many and many-to-many. BPTT applies the chain rule backward through time. Repeated Jacobian multiplication can cause vanishing or exploding gradients. LSTM adds a cell state with forget, input and output gates; GRU uses update and reset gates. Bidirectional RNNs use past and future context and therefore are not strictly causal for streaming.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
h_t=\phi(W_{xh}x_t+W_{hh}h_{t-1}+b_h)
$$

`h_t=φ(W_xx x_t+W_hh h_(t−1)+b)`. LSTM: `c_t=f_t⊙c_(t−1)+i_t⊙ĉ_t`; `h_t=o_t⊙tanh(c_t)`.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For recurrence h_t=0.5h_(t−1), a gradient propagated 10 steps is scaled by 0.5^10≈0.00098. With multiplier 1.5 it grows by 1.5^10≈57.7. This illustrates vanishing and exploding behaviour.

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

Implement a vanilla cell and character-level sequence model. Plot gradient norm by time distance. Compare RNN, LSTM and GRU with matched hidden sizes and report sequence lengths and truncation.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-12-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

BPTT is not itself a cure for vanishing gradients. Truncated BPTT limits memory but truncates long-range credit assignment. Padding must be excluded from loss; bidirectional models use future information.

## 10. Advanced directions

Study recurrent dropout, attention-augmented RNNs, teacher forcing, exposure bias and state-space sequence models.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-12-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-12-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-12-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-12-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 13: Sequence-to-Sequence Learning and Attention Mechanisms](Module-13) — see how this concept is used in a later architecture or research setting.
- [Module 14: Transformer Architecture and Attention Mechanisms](Module-14) — see how this concept is used in a later architecture or research setting.
- [Module 23: Large Language Models and Multimodal Deep Learning](Module-23) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. EMNLP.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-12-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
