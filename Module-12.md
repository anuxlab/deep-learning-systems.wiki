# Module 12: Recurrent Neural Networks, LSTM and GRU

**Level:** Intermediate  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Recurrent networks process sequences by updating a hidden state over time while reusing the same parameters at each step. This provides a mechanism for temporal context, but long dependency paths can cause vanishing or exploding gradients. LSTM and GRU gates regulate information flow.

### How the ideas develop

Unroll a vanilla RNN over a short sequence and calculate its hidden states. Study many-to-one and many-to-many layouts, BPTT and gradient clipping. Then examine LSTM cell state and gates, followed by the GRU simplification.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Unroll an RNN and derive recurrent gradients.
- Explain long-range dependency difficulties.
- Compare LSTM and GRU gates.

## Prerequisites and connections

Modules 01–03 and 05–10 provide the tensor, calculus, sequence-loss and optimization foundations for recurrent models.

**Useful background**
- [[Module-01|Module 01: Tensor Mathematics]]
- [[Module-02|Module 02: Calculus and Chain Rule]]
- [[Module-06|Module 06: Loss Functions]]
- [[Module-08|Module 08: Optimization]]
- [[Module-09|Module 09: Gradient Flow]]

**Where these ideas are used next**
- [[Module-13|Module 13: Sequence-to-Sequence and Attention]]
- [[Module-14|Module 14: Transformer Architecture]]
- [[Module-23|Module 23: Large Language Models]]

## Navigation
- [[Module-12-Lesson-Map|Lesson Map]]
- [[Module-12-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-12-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-12-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-12-Research-Extensions|Research Extensions]]
- [[Module-12-recurrent-neural-networks-lstm-gru|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-12-Lesson-01|Sequential data, temporal dependence and variable length]]
2. [[Module-12-Lesson-02|Parameter sharing across time]]
3. [[Module-12-Lesson-03|Vanilla RNN equations and unrolled graph]]
4. [[Module-12-Lesson-04|Many-to-one, one-to-many and many-to-many]]
5. [[Module-12-Lesson-05|Character-level language modelling]]
6. [[Module-12-Lesson-06|Sequence loss and teacher forcing (extension)]]
7. [[Module-12-Lesson-07|BPTT and truncated BPTT]]
8. [[Module-12-Lesson-08|Vanishing/exploding gradients and clipping]]
9. [[Module-12-Lesson-09|Bidirectional and stacked RNNs]]
10. [[Module-12-Lesson-10|LSTM cell/hidden state and forget/input/output gates]]
11. [[Module-12-Lesson-11|GRU update/reset gates and LSTM comparison]]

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

RNNs process ordered sequences by reusing the same transition parameters at each time step. Hidden state carries information forward. BPTT differentiates through the unrolled computation graph; long products of Jacobians can cause vanishing or exploding gradients. LSTM and GRU introduce gates to control information flow.

### 2. Core mathematical formulation

Vanilla RNN:
$$
h_t=\phi(W_{xh}x_t+W_{hh}h_{t-1}+b_h),
\qquad y_t=g(W_{hy}h_t+b_y).
$$

LSTM cell:
$$
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,
\qquad h_t=o_t\odot\tanh(c_t).
$$

### 3. Worked reasoning example

A sequence of length T reuses W_hh at each step. Backpropagation therefore accumulates contributions to the same parameter from every time step. Truncated BPTT limits the backward horizon, trading memory and compute for a shorter gradient path.

### 4. Conceptual flow

```mermaid
flowchart LR
  X1[x1] --> H1[h1]
  H0[h0] --> H1
  X2[x2] --> H2[h2]
  H1 --> H2
  X3[x3] --> H3[h3]
  H2 --> H3
```

### 5. Implementation and verification

Build a character-level next-token model and print each tensor shape. Compare vanilla RNN, GRU and LSTM on a long-range dependency task; track gradient norms over time.

### 6. Common failure modes and misconceptions

Gradient clipping mitigates exploding gradients but does not restore information lost to vanishing gradients. Truncated BPTT changes the gradient horizon. Padding and masking are required for variable-length batches.

### 7. Advanced and research directions

Study bidirectional RNNs, sequence packing, attention-based sequence models, state-space models and recurrent alternatives for long contexts.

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
