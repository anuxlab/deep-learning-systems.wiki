# Module 13: Sequence-to-Sequence Learning and Attention Mechanisms

**Level:** Intermediate–Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Sequence-to-sequence models map an input sequence to an output sequence, often of a different length. Encoder-decoder models provide a general framework for translation and captioning. Attention allows a decoder to select relevant encoder information at each output step.

### How the ideas develop

Understand encoder states, decoder states and teacher forcing. Identify the information bottleneck in a fixed context vector. Derive attention scores, normalized weights and context vectors, and inspect how attention changes the information path.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain the fixed-context bottleneck.
- Calculate attention weights and context.
- Explain content-dependent alignment.

## Prerequisites and connections

Module 12 introduces recurrent sequence models; this module develops encoder–decoder learning and attention.

**Useful background**
- [[Module-12|Module 12: Recurrent Neural Networks, LSTM and GRU]]
- [[Module-06|Module 06: Loss Functions]]

**Where these ideas are used next**
- [[Module-14|Module 14: Transformer Architecture]]
- [[Module-15|Module 15: Positional Encoding]]
- [[Module-23|Module 23: LLMs and Multimodal Learning]]

## Navigation
- [[Module-13-Lesson-Map|Lesson Map]]
- [[Module-13-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-13-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-13-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-13-Research-Extensions|Research Extensions]]
- [[Module-13-sequence-to-sequence-learning-attention-mechanisms|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-13-Lesson-01|Encoder–decoder architecture and fixed-context bottleneck]]
2. [[Module-13-Lesson-02|Variable-length input/output sequences]]
3. [[Module-13-Lesson-03|Machine translation pipeline]]
4. [[Module-13-Lesson-04|Teacher forcing and inference decoding]]
5. [[Module-13-Lesson-05|Greedy decoding and beam search (extension)]]
6. [[Module-13-Lesson-06|Attention scores, alignment weights and context vectors]]
7. [[Module-13-Lesson-07|Additive and dot-product attention]]
8. [[Module-13-Lesson-08|RNN attention and image captioning with attention]]
9. [[Module-13-Lesson-09|Alternative image-captioning modelling choices]]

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

Sequence-to-sequence models map an input sequence to an output sequence, often with different lengths. An encoder produces contextual representations; a decoder generates outputs conditionally. Attention lets the decoder retrieve relevant encoder states instead of relying on a single fixed-size vector.

### 2. Core mathematical formulation

A basic attention score and context are
$$
e_{t,i}=s_t^\top h_i,
\quad
\alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})},
\quad
c_t=\sum_i\alpha_{t,i}h_i.
$$

The decoder predicts $p(y_t\mid y_{<t},x)$.

### 3. Worked reasoning example

If attention weights over three encoder states are (0.1, 0.7, 0.2), the context vector is $0.1h_1+0.7h_2+0.2h_3$. The second encoder state contributes most strongly to this decoder step.

### 4. Conceptual flow

```mermaid
flowchart LR
  A[Source tokens] --> B[Encoder]
  B --> C[Encoder states]
  C --> D[Attention]
  E[Previous target tokens] --> F[Decoder]
  D --> F
  F --> G[Next-token distribution]
```

### 5. Implementation and verification

Implement teacher forcing during training and autoregressive decoding during inference. Mask padding tokens in attention and compare greedy decoding with beam search.

### 6. Common failure modes and misconceptions

Teacher forcing creates a train/inference mismatch. Attention weights are not automatically faithful explanations. Exposure bias can compound errors during autoregressive generation.

### 7. Advanced and research directions

Study coverage mechanisms, monotonic attention, pointer-generator networks, beam-search calibration and retrieval-augmented sequence generation.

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
