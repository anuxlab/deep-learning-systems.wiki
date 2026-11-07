# Module 04: Biological Neurons, MP Neurons and Perceptrons

**Level:** Beginner  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Artificial neural networks take inspiration from biological information processing but use simplified mathematical units. The McCulloch–Pitts neuron models thresholded Boolean computation; the perceptron introduces adjustable weights and a learnable linear decision boundary.

### How the ideas develop

Understand inputs, weights, thresholds and activation first. Then represent AND, OR and related Boolean functions geometrically. Study the perceptron update and linear separability, using XOR to understand the limitation of a single linear unit.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain threshold units.
- Derive a linear decision boundary.
- Explain why one perceptron cannot represent XOR.

## Prerequisites and connections

Modules 01–03 provide useful mathematical preparation, but this module can also be read as an intuitive starting point.

**Useful background**
- [[Module-01|Module 01: Linear Algebra and Tensor Mathematics]]
- [[Module-03|Module 03: Probability and Statistics]]

**Where these ideas are used next**
- [[Module-05|Module 05: Activation Functions and Expressivity]]
- [[Module-07|Module 07: Feedforward Networks and Backpropagation]]

## Navigation
- [[Module-04-Lesson-Map|Lesson Map]]
- [[Module-04-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-04-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-04-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-04-Research-Extensions|Research Extensions]]
- [[Module-04-biological-neurons-mp-neurons-perceptrons|Master curriculum module specification]]

## Focused submodules and topic extensions

The pages below provide focused treatments of substantial concepts that benefit from a separate explanation.

- [[Module-04A-Biological-and-MP-Neuron-Models|04A — Biological Neuron Analogy and McCulloch–Pitts Threshold Neuron]] — Explains biological inspiration and the McCulloch–Pitts threshold model.
- [[Module-04B-Perceptron-Geometry-and-Learning|04B — Perceptron, Linear Separability, Decision Geometry and XOR]] — Studies linear decision boundaries, perceptron learning and XOR.

## Topic-wise lessons
1. [[Module-04-Lesson-01|Biological neuron: dendrites, soma, axon and synapse]]
2. [[Module-04-Lesson-02|Excitatory and inhibitory inputs]]
3. [[Module-04-Lesson-03|McCulloch–Pitts threshold neuron]]
4. [[Module-04-Lesson-04|Boolean functions AND, OR, NOT, NAND and NOR]]
5. [[Module-04-Lesson-05|Geometric decision boundaries and hyperplanes]]
6. [[Module-04-Lesson-06|Perceptron with real-valued inputs, weights and bias]]
7. [[Module-04-Lesson-07|Perceptron learning algorithm]]
8. [[Module-04-Lesson-08|Linear separability and single-perceptron limitations]]
9. [[Module-04-Lesson-09|XOR as a non-linearly separable example]]
10. [[Module-04-Lesson-10|Vector form of input, weights and bias]]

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

The biological neuron analogy motivates artificial threshold units but should not be mistaken for a faithful model of neurobiology. The McCulloch–Pitts neuron computes a thresholded weighted input. The perceptron learns a linear decision boundary and introduces an error-driven update rule.

### 2. Core mathematical formulation

A threshold unit is
$$
y=\mathbb{1}\left[\sum_{i=1}^{d}w_ix_i+b\geq0\right].
$$

For a misclassified example, a perceptron update is
$$
w\leftarrow w+\eta(y-\hat y)x,
\qquad
b\leftarrow b+\eta(y-\hat y).
$$

A linear decision boundary satisfies $w^\top x+b=0$.

### 3. Worked reasoning example

For AND on binary inputs, choose $w=(1,1)$ and threshold 1.5: only input (1,1) crosses the threshold. A single perceptron cannot represent XOR because XOR is not linearly separable in the original two-dimensional input space.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Input features x] --> B[Weighted sum w dot x]
  C[Bias b] --> B
  B --> D{Sum >= threshold?}
  D -->|Yes| E[Output 1]
  D -->|No| F[Output 0]
```

### 5. Implementation and verification

Enumerate all Boolean input combinations and verify the truth table. Plot the decision boundary for two features. For XOR, show that no single straight line separates positive and negative examples.

### 6. Common failure modes and misconceptions

A threshold unit and a differentiable sigmoid unit are different models. Perceptron convergence requires linearly separable training data. The biological analogy is conceptual; real neurons have temporal dynamics, complex dendritic computation and biochemical processes.

### 7. Advanced and research directions

Study kernel perceptrons, margin-based classifiers, support vector machines and the relationship between linear separability and feature representations.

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
