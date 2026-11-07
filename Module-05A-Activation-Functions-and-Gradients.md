# 05A — Activation Functions, Output Units and Gradient Behaviour

<sub>Focused study page · Parent: [[Module-05|Module 05]]</sub>

## Starting point

This focused chapter develops one part of **Activation Functions, Neural Network Units and Expressivity**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Compare activation functions by output range, smoothness, saturation and derivative behaviour, and select outputs appropriate to the task.

## Mathematical formulation

Sigmoid and tanh:
$$\sigma(z)=\frac{1}{1+e^{-z}},\qquad
\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}}.$$

ReLU and Leaky ReLU:
$$\operatorname{ReLU}(z)=\max(0,z),\quad
\operatorname{LReLU}(z)=\max(\alpha z,z).$$

Softmax:
$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}.$$

## Worked example and intuition

For sigmoid, derivative is sigma(z)(1-sigma(z)); at z=0 it is 0.25, while at large positive or negative z it approaches zero. This illustrates saturation and small gradients.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Task output] --> B{Task type}
 B --> C[Binary: sigmoid logit]
 B --> D[Multiclass: softmax logits]
 B --> E[Regression: linear output]
 C --> F[Task loss]
 D --> F
 E --> F
```

## Practical implementation and verification

Plot activations and derivatives. Compare sigmoid, tanh, ReLU, Leaky ReLU, GELU and SiLU. Pair each output layer with an appropriate objective.

## Common misconceptions and failure modes

Do not apply softmax before a logits-based cross-entropy function unless the API explicitly requires probabilities. ReLU has a zero-gradient region for negative inputs. Sigmoid saturation can slow learning.

## Further study and research extensions

Study gated activations, GELU/SiLU, activation sparsity and activation/normalization interactions.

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
