# 07A — Feedforward Networks, Layers and Forward Propagation

<sub>Focused study page · Parent: [[Module-07|Module 07]]</sub>

## Starting point

This focused chapter develops one part of **Feedforward Neural Networks and Backpropagation**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Trace how inputs are transformed through layers to produce predictions, and understand the roles of weights, biases, activations and hidden representations.

## Mathematical formulation

For layer l:
$$z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)},\qquad
a^{(l)}=\phi(z^{(l)}).$$

For a batch:
$$Z^{(l)}=A^{(l-1)}W^{(l)}+\mathbf 1(b^{(l)})^\top.$$

## Worked example and intuition

For a one-neuron layer with x=2, w=0.5 and b=-0.2, preactivation is 0.8. A ReLU output is 0.8; a sigmoid output is approximately 0.69.

## Conceptual flowchart

```mermaid
flowchart LR
 A[Input features] --> B[Affine layer]
 B --> C[Activation]
 C --> D[Hidden representation]
 D --> E[Output layer]
 E --> F[Prediction]
```

## Practical implementation and verification

Implement a two-layer MLP forward pass in NumPy. Print every preactivation and activation shape; compare with PyTorch.

## Common misconceptions and failure modes

The order of matrix multiplication depends on whether examples are rows or columns. Keep the convention consistent. A hidden representation is learned, not a manually assigned feature.

## Further study and research extensions

Study residual MLPs, normalization placement, parameter counting and initialization.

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
