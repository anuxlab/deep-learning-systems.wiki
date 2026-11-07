# 02A — Limits, Derivatives and the Chain Rule

<sub>Focused study page · Parent: [[Module-02|Module 02]]</sub>

## Starting point

This focused chapter develops one part of **Calculus, Multivariable Calculus and Matrix Differentiation**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Build the one-variable calculus needed to understand local sensitivity and the derivative composition that underlies backpropagation.

## Mathematical formulation

The derivative is the limiting rate of change:
$$f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}.$$

Product and chain rules:
$$(fg)'=f'g+fg',\qquad
\frac{d}{dx}f(g(x))=f'(g(x))g'(x).$$

For gradient descent on a scalar parameter:
$$w_{t+1}=w_t-\eta\frac{dL}{dw}.$$

## Worked example and intuition

For f(w)=0.5(w-3)^2, the derivative is w-3. At w=1 the derivative is -2; with eta=0.1, the update is 1.2.

## Conceptual flowchart

```mermaid
flowchart LR
 A[Input x] --> B[g(x)]
 B --> C[f(g(x))]
 C -. local derivative .-> D[Chain rule product]
 D --> E[Derivative with respect to x]
```

## Practical implementation and verification

Differentiate polynomial, exponential, sigmoid and tanh expressions by hand. Compare analytic derivatives to centered finite differences at several points.

## Common misconceptions and failure modes

The derivative is local. A small derivative does not prove a global minimum. Finite differences approximate derivatives and are sensitive to numerical step size.

## Further study and research extensions

Study subgradients, directional derivatives, Taylor series and nonsmooth optimization.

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
