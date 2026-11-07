[[Module-13|Module 13 home]] | [[Module-13-Lesson-05|← Previous lesson]] | [[Module-13-Lesson-07|Next lesson →]]

# Lesson 06: Attention scores, alignment weights and context vectors

**Parent module:** Module 13 — Sequence-to-Sequence Learning and Attention Mechanisms  

## Introduction: Attention scores, alignment weights and context vectors

This lesson examines **Attention scores, alignment weights and context vectors** as a building block of sequence-to-sequence learning and attention mechanisms. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

Start by identifying the inputs, outputs, assumptions and dimensions involved. Work through a small example by hand before relying on a library implementation. When the topic involves learning, distinguish the model's forward computation from the objective and the parameter update; when it involves an architecture, trace the information flow and tensor shapes. Finally, consider when the method may fail and which later topics build on it.

## Learning purpose
Begin with the motivation and prerequisites introduced in the lesson-specific introduction. Identify the inputs, outputs and assumptions before studying the formal details.

## What to learn
- Precise definition and terminology.
- Motivation: what problem does this concept address?
- Assumptions and where the concept applies.
- Mathematical formulation, with every symbol defined.
- Tensor shapes and computational interpretation, where relevant.
- A small worked example.
- Common misconceptions and failure cases.
- Connections to earlier and later lessons.

## Mathematical treatment
Use the equations and mechanism described in the technical explanation below as a starting point. Define every symbol, check dimensions, and work through a small example that can be verified independently.

## Implementation and verification
Where applicable:
- Build a minimal NumPy implementation.
- Reproduce the operation in PyTorch.
- Test shapes, boundary cases and numerical stability.
- Compare outputs or gradients against an independent calculation.

## Check your understanding
1. State the concept in your own words.
2. What assumptions does it make?
3. How does it connect to the other lessons in this module?
4. What would fail if one of its assumptions were violated?

## Further study
Use the module reference list to identify a textbook treatment or original paper. Record which claims are supported by the source and which observations come from your own implementation.


---

[[Module-13|Module 13 home]] | [[Module-13-Lesson-05|← Previous lesson]] | [[Module-13-Lesson-07|Next lesson →]]


## Focused technical explanation

### Concept and role

**Attention scores, alignment weights and context vectors** should be understood in relation to the central problem of Module 13: Sequence-to-sequence models map an input sequence to an output sequence, often with different lengths. An encoder produces contextual representations; a decoder generates outputs conditionally. Attention lets the decoder retrieve relevant encoder states instead of relying on a single fixed-size vector.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

A basic attention score and context are
$$
e_{t,i}=s_t^\top h_i,
\quad
\alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})},
\quad
c_t=\sum_i\alpha_{t,i}h_i.
$$

The decoder predicts $p(y_t\mid y_{<t},x)$.

### How to reason through the topic

If attention weights over three encoder states are (0.1, 0.7, 0.2), the context vector is $0.1h_1+0.7h_2+0.2h_3$. The second encoder state contributes most strongly to this decoder step.

### Practical verification

Implement teacher forcing during training and autoregressive decoding during inference. Mask padding tokens in attention and compare greedy decoding with beam search.

### Misconceptions to avoid

Teacher forcing creates a train/inference mismatch. Attention weights are not automatically faithful explanations. Exposure bias can compound errors during autoregressive generation.

### Exercises

1. Give a precise definition of **Attention scores, alignment weights and context vectors** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 13 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
