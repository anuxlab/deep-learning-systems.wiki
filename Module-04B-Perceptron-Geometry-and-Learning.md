# 04B — Perceptron, Linear Separability, Decision Geometry and XOR

<sub>Focused study page · Parent: [[Module-04|Module 04]]</sub>

## Starting point

This focused chapter develops one part of **Biological Neurons, MP Neurons and Perceptrons**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Study the perceptron as a learnable linear classifier and understand exactly why a single linear boundary cannot represent XOR.

## Mathematical formulation

Prediction:
$$\hat y=\mathbb 1(w^\top x+b\geq0).$$

Perceptron update for labels $y\in\{-1,+1\}$:
$$w\leftarrow w+\eta yx,\qquad b\leftarrow b+\eta y$$
when $y(w^\top x+b)\leq0$.

Decision boundary: $w^\top x+b=0$.

## Worked example and intuition

Plot XOR points (0,0),(1,1) in one class and (0,1),(1,0) in the other. Any line that separates one positive corner also fails to isolate the other; a hidden layer can transform the representation.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Feature vectors] --> B[Linear score w dot x + b]
 B --> C{Correct side of hyperplane?}
 C -->|Yes| D[Keep parameters]
 C -->|No| E[Perceptron update]
 E --> B
```

## Practical implementation and verification

Implement perceptron learning on linearly separable 2D points. Plot each update's decision boundary. Then test XOR and explain non-convergence in terms of separability.

## Common misconceptions and failure modes

Perceptron convergence theorem assumes linearly separable data. The algorithm does not produce calibrated probabilities. A single perceptron cannot represent XOR in the original feature space.

## Further study and research extensions

Study margin perceptrons, kernels, SVMs and learned feature maps.

## Suggested study sequence

1. Read the parent module's overview and learning outcomes.
2. Work through this page's equations without skipping symbol definitions.
3. Solve the numerical example independently.
4. Implement the smallest version of the operation in NumPy.
5. Verify the same result with PyTorch where applicable.
6. Complete the parent module's related lesson pages.
7. Record questions, experiments and references in your learning notes.

## Completion checklist

- [ ] Explain the concept and its assumptions.
- [ ] Derive or interpret the main equation.
- [ ] Reproduce the worked example independently.
- [ ] Trace dimensions and tensor shapes.
- [ ] Implement or numerically verify the method.
- [ ] Explain at least one limitation and one extension.

> **Scope note:** Course-core labels identify material represented in the course coverage baseline. Foundation labels identify prerequisite mathematical or conceptual material. Advanced-extension labels identify material added to broaden the learning path; they should not be mistaken for a claim that the topic was explicitly taught in the course.
