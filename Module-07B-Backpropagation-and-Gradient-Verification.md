# 07B — Backpropagation: Chain Rule, Vectorization and Gradient Checking

<sub>Focused study page · Parent: [[Module-07|Module 07]]</sub>

## Starting point

This focused chapter develops one part of **Feedforward Neural Networks and Backpropagation**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Derive gradients for weights and biases and understand how the backward pass efficiently reuses intermediate values from the forward pass.

## Mathematical formulation

For $a^{(l)}=\phi(z^{(l)})$ and $z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)}$:
$$\delta^{(l)}=\frac{\partial L}{\partial z^{(l)}}.$$

Then
$$\frac{\partial L}{\partial W^{(l)}}=
\delta^{(l)}(a^{(l-1)})^\top,\quad
\frac{\partial L}{\partial b^{(l)}}=\delta^{(l)}.$$

For a batch, sum or average the per-example contributions according to the loss reduction.

## Worked example and intuition

For a single linear neuron with L=0.5( wx-y ) squared, derivative with respect to w is (wx-y)x. Substitute small values and verify with finite differences.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Forward pass caches activations] --> B[Compute loss]
 B --> C[Output gradient]
 C --> D[Backpropagate through layers]
 D --> E[Accumulate dW and db]
 E --> F[Compare / update]
```

## Practical implementation and verification

Implement backprop for a two-layer MLP. Compare each gradient to PyTorch autograd and finite differences. Test batch size 1 and batch size greater than 1.

## Common misconceptions and failure modes

Backpropagation computes gradients; the optimizer updates parameters. Bias gradients sum across examples. Forgetting the batch mean changes gradient scale.

## Further study and research extensions

Study gradient accumulation, checkpointing, reverse-mode autodiff and custom autograd functions.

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
