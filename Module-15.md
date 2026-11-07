# Module 15: Positional Encoding and Modern Attention Variants

**Level:** Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Self-attention alone does not encode sequence order: permuting tokens permutes the outputs in the same way. Positional information supplies order or relative displacement. Different positional schemes make different trade-offs in extrapolation, efficiency and representation.

### How the ideas develop

Compare learned and sinusoidal absolute positions with relative biases and rotary position embeddings. Understand how position affects queries, keys or attention logits. Consider long-context behaviour and the distinction between absolute and relative position.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain why position is needed.
- Derive sinusoidal encoding.
- Compare absolute and relative positions.

## Prerequisites and connections

Read Module 14 first for scaled dot-product and multi-head attention; this module focuses on position and attention variants.

**Useful background**
- [[Module-14|Module 14: Transformer Architecture and Attention]]

**Where these ideas are used next**
- [[Module-23|Module 23: Large Language Models]]
- [[Module-24|Module 24: Evaluation and Efficient Deep Learning]]

## Navigation
- [[Module-15-Lesson-Map|Lesson Map]]
- [[Module-15-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-15-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-15-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-15-Research-Extensions|Research Extensions]]
- [[Module-15-positional-encoding-modern-attention-variants|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-15-Lesson-01|Why content-only self-attention lacks sequence order]]
2. [[Module-15-Lesson-02|Constant and one-hot positional representations]]
3. [[Module-15-Lesson-03|Learned positional embeddings]]
4. [[Module-15-Lesson-04|Sinusoidal encoding and frequency interpretation]]
5. [[Module-15-Lesson-05|Relative positions: Transformer-XL and Shaw]]
6. [[Module-15-Lesson-06|T5 relative position bias]]
7. [[Module-15-Lesson-07|DeBERTa disentangled attention]]
8. [[Module-15-Lesson-08|RoPE]]
9. [[Module-15-Lesson-09|ALiBi]]
10. [[Module-15-Lesson-10|Context length and position extrapolation]]

## How to complete this module
1. Study the lessons in prerequisite order.
2. Write a notation sheet and derive central equations.
3. Solve at least one hand-worked example per major mechanism.
4. Implement core operations where appropriate.
5. Verify outputs and gradients.
6. Complete conceptual and coding exercises.
7. Record limitations and research extensions.

## Completion status
- [ ] Conceptual understanding
- [ ] Mathematical derivations
- [ ] Worked numerical examples
- [ ] NumPy implementation (where applicable)
- [ ] PyTorch implementation (where applicable)
- [ ] Tests and numerical verification
- [ ] Experiments and interpretation
- [ ] Revision and self-assessment


## Technical chapter

### 1. Why this area matters

Self-attention alone does not encode token order. Positional methods inject sequence position or relative displacement into the representation or attention computation. Different schemes trade off learned flexibility, extrapolation and compatibility with attention variants.

### 2. Core mathematical formulation

Sinusoidal positional encoding:
$$
PE(pos,2i)=\sin\left(pos/10000^{2i/d}\right),
$$
$$
PE(pos,2i+1)=\cos\left(pos/10000^{2i/d}\right).
$$

Rotary embeddings rotate query/key coordinate pairs by position-dependent angles before their dot product.

### 3. Worked reasoning example

For two tokens with identical embeddings but different positions, adding distinct positional vectors makes their input representations different. Relative schemes instead make attention depend explicitly on the displacement between positions.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Token embeddings] --> B{Position strategy}
  B --> C[Absolute: add position vector]
  B --> D[Relative: modify attention score]
  B --> E[RoPE: rotate Q and K]
  B --> F[ALiBi: add distance bias]
  C --> G[Attention layers]
  D --> G
  E --> G
  F --> G
```

### 5. Implementation and verification

Visualize positional vectors and pairwise attention biases for a short sequence. Test behaviour on sequence lengths longer than the training context and report extrapolation limitations.

### 6. Common failure modes and misconceptions

Position encoding is not the same as token embedding. Learned absolute embeddings may be tied to a fixed context length. RoPE and ALiBi are not interchangeable; they modify attention in different ways.

### 7. Advanced and research directions

Study RoPE scaling, YaRN, NTK-aware scaling, relative bias, ALiBi, position interpolation and long-context evaluation.

### 8. Suggested practical assignment

1. Reproduce the smallest mathematical example by hand.
2. Implement the central operation using NumPy.
3. Implement the same operation using PyTorch.
4. Compare outputs and gradients with numerical tolerances.
5. Change one assumption or hyperparameter and document what changes.
6. Record environment, random seed, data split, compute budget and limitations.

### 9. Completion criteria

- [ ] Explain the motivation and assumptions without notes.
- [ ] Derive the principal equations and define every symbol.
- [ ] Complete at least one worked numerical example.
- [ ] Trace tensor shapes through the computation.
- [ ] Implement and test the central mechanism.
- [ ] Explain at least two failure modes.
- [ ] Read one primary paper and summarize its contribution and limitations.


> **Content status:** This page now contains a technical chapter and a practical learning specification. The linked lesson pages provide focused subtopic treatment; experiments are not claimed complete until their result logs are added.
