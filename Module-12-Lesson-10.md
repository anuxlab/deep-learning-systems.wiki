[[Module-12|Module 12 home]] | [[Module-12-Lesson-09|← Previous lesson]] | [[Module-12-Lesson-11|Next lesson →]]

# Lesson 10: LSTM cell/hidden state and forget/input/output gates

**Parent module:** Module 12 — Recurrent Neural Networks, LSTM and GRU  

## Introduction: LSTM cell/hidden state and forget/input/output gates

This lesson examines **LSTM cell/hidden state and forget/input/output gates** as a building block of recurrent neural networks, lstm and gru. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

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

[[Module-12|Module 12 home]] | [[Module-12-Lesson-09|← Previous lesson]] | [[Module-12-Lesson-11|Next lesson →]]


## Focused technical explanation

### Concept and role

**LSTM cell/hidden state and forget/input/output gates** should be understood in relation to the central problem of Module 12: RNNs process ordered sequences by reusing the same transition parameters at each time step. Hidden state carries information forward. BPTT differentiates through the unrolled computation graph; long products of Jacobians can cause vanishing or exploding gradients. LSTM and GRU introduce gates to control information flow.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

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

### How to reason through the topic

A sequence of length T reuses W_hh at each step. Backpropagation therefore accumulates contributions to the same parameter from every time step. Truncated BPTT limits the backward horizon, trading memory and compute for a shorter gradient path.

### Practical verification

Build a character-level next-token model and print each tensor shape. Compare vanilla RNN, GRU and LSTM on a long-range dependency task; track gradient norms over time.

### Misconceptions to avoid

Gradient clipping mitigates exploding gradients but does not restore information lost to vanishing gradients. Truncated BPTT changes the gradient horizon. Padding and masking are required for variable-length batches.

### Exercises

1. Give a precise definition of **LSTM cell/hidden state and forget/input/output gates** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 12 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
