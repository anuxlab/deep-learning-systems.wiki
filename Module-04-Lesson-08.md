[[Module-04|Module 04 home]] | [[Module-04-Lesson-07|← Previous lesson]] | [[Module-04-Lesson-09|Next lesson →]]

# Lesson 08: Linear separability and single-perceptron limitations

**Parent module:** Module 04 — Biological Neurons, MP Neurons and Perceptrons  

## Introduction: Linear separability and single-perceptron limitations

This lesson examines **Linear separability and single-perceptron limitations** as a building block of biological neurons, mp neurons and perceptrons. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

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

[[Module-04|Module 04 home]] | [[Module-04-Lesson-07|← Previous lesson]] | [[Module-04-Lesson-09|Next lesson →]]


## Focused technical explanation

### Concept and role

**Linear separability and single-perceptron limitations** should be understood in relation to the central problem of Module 04: The biological neuron analogy motivates artificial threshold units but should not be mistaken for a faithful model of neurobiology. The McCulloch–Pitts neuron computes a thresholded weighted input. The perceptron learns a linear decision boundary and introduces an error-driven update rule.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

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

### How to reason through the topic

For AND on binary inputs, choose $w=(1,1)$ and threshold 1.5: only input (1,1) crosses the threshold. A single perceptron cannot represent XOR because XOR is not linearly separable in the original two-dimensional input space.

### Practical verification

Enumerate all Boolean input combinations and verify the truth table. Plot the decision boundary for two features. For XOR, show that no single straight line separates positive and negative examples.

### Misconceptions to avoid

A threshold unit and a differentiable sigmoid unit are different models. Perceptron convergence requires linearly separable training data. The biological analogy is conceptual; real neurons have temporal dynamics, complex dendritic computation and biochemical processes.

### Exercises

1. Give a precise definition of **Linear separability and single-perceptron limitations** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 04 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
