# Module 05: Activation Functions, Neural Network Units and Expressivity

**Level:** Beginner–Intermediate  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

A stack of linear transformations remains linear, regardless of its depth. Activation functions introduce nonlinearity, allowing networks to represent complex decision boundaries and input-output relationships. Their derivatives also influence gradient flow during training.

### How the ideas develop

Compare step, sigmoid, tanh, ReLU, Leaky ReLU and softmax. For each, examine range, derivative, saturation and numerical behaviour. Then connect nonlinearity to approximation capacity and the role of depth and width.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain why stacked linear layers remain linear.
- Compare activation ranges and derivatives.
- State what universal approximation does and does not guarantee.

## Prerequisites and connections

Module 04 introduces threshold units and perceptrons; this module generalizes them with differentiable nonlinearities.

**Useful background**
- [[Module-04|Module 04: Biological Neurons and Perceptrons]]
- [[Module-02|Module 02: Calculus and the Chain Rule]]

**Where these ideas are used next**
- [[Module-06|Module 06: Loss Functions]]
- [[Module-07|Module 07: Feedforward Networks]]
- [[Module-11|Module 11: Convolutional Neural Networks]]
- [[Module-14|Module 14: Transformer Architecture]]

## Navigation
- [[Module-05-Lesson-Map|Lesson Map]]
- [[Module-05-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-05-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-05-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-05-Research-Extensions|Research Extensions]]
- [[Module-05-activation-functions-neural-network-units-expressivity|Master curriculum module specification]]

## Focused submodules and topic extensions

The pages below provide focused treatments of substantial concepts that benefit from a separate explanation.

- [[Module-05A-Activation-Functions-and-Gradients|05A — Activation Functions, Output Units and Gradient Behaviour]] — Compares activation functions and their gradients.
- [[Module-05B-Nonlinearity-Expressivity-and-Approximation|05B — Nonlinearity, Decision Regions, Universal Approximation and Depth]] — Explains why nonlinearities matter and how depth affects expressivity.

## Topic-wise lessons
1. [[Module-05-Lesson-01|Linear, step and sigmoid units]]
2. [[Module-05-Lesson-02|Tanh, ReLU, Leaky ReLU, PReLU, ELU, GELU, SiLU/Swish and Mish]]
3. [[Module-05-Lesson-03|Softmax and probabilistic outputs]]
4. [[Module-05-Lesson-04|Pre-activation and post-activation]]
5. [[Module-05-Lesson-05|Derivatives and saturation]]
6. [[Module-05-Lesson-06|Composition of nonlinear functions]]
7. [[Module-05-Lesson-07|Decision regions from hidden layers]]
8. [[Module-05-Lesson-08|Universal approximation theorem: statement, intuition and limitations]]
9. [[Module-05-Lesson-09|Depth versus width and representation capacity]]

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

An activation function introduces non-linearity. Without non-linear activations, composing affine layers remains one affine transformation, regardless of depth. Activation choice affects gradient flow, output range, smoothness and optimization.

### 2. Core mathematical formulation

Common activations:
$$
\sigma(z)=\frac{1}{1+e^{-z}},
\qquad
\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}},
$$
$$
\mathrm{ReLU}(z)=\max(0,z),
\qquad
\mathrm{GELU}(z)=z\Phi(z).
$$

For multiclass logits $z_k$, softmax is
$$
p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}.
$$

### 3. Worked reasoning example

A two-layer linear network $W_2(W_1x)$ equals $(W_2W_1)x$. Adding a non-linearity gives $W_2\phi(W_1x)$, which generally cannot be collapsed into one linear map and can form non-linear decision regions.

### 4. Conceptual flow

```mermaid
flowchart LR
  A[Input] --> B[Affine transformation]
  B --> C[Non-linear activation]
  C --> D[Next layer]
  D --> E[Prediction]
```

### 5. Implementation and verification

Plot activation functions and their derivatives over a broad input range. Compare saturation and gradient magnitudes. For classification, pass logits to a stable cross-entropy loss instead of manually composing softmax and logarithms.

### 6. Common failure modes and misconceptions

Sigmoid saturates for large positive or negative inputs. ReLU can produce inactive units. Softmax outputs sum to one but does not guarantee calibrated probabilities. GELU and SiLU are smooth alternatives, not universally superior choices.

### 7. Advanced and research directions

Study universal approximation assumptions, expressivity versus depth, activation sparsity, gated activations and normalization interactions.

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
