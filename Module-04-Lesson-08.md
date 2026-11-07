[[Module-04|Module 04 home]] | [[Module-04-Lesson-07|← Previous lesson]] | [[Module-04-Lesson-09|Next lesson →]]

# Lesson 08: Linear separability and single-perceptron limitations

**Parent module:** Module 04 — Biological Neurons, MP Neurons and Perceptrons  
**Scope:** Course Core

## Learning purpose
Understand this concept as part of the larger module. Begin with its motivation and prerequisite ideas before moving to equations or implementation.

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
Document the relevant equations and derive them step by step. Include at least one numerical example that can be checked manually. If the concept is not primarily mathematical, explain its algorithmic or architectural mechanism instead.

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
Consult the module references and the original/authoritative source for this topic. Add citations when this lesson is expanded into a full textbook page.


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
