[[Module-07|Module 07 home]] | [[Module-07-Lesson-03|← Previous lesson]] | [[Module-07-Lesson-05|Next lesson →]]

# Lesson 04: Backpropagation for single and multilayer networks

**Parent module:** Module 07 — Feedforward Neural Networks and Backpropagation  

## Introduction: Backpropagation for single and multilayer networks

This lesson examines **Backpropagation for single and multilayer networks** as a building block of feedforward neural networks and backpropagation. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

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

[[Module-07|Module 07 home]] | [[Module-07-Lesson-03|← Previous lesson]] | [[Module-07-Lesson-05|Next lesson →]]


## Focused technical explanation

### Concept and role

**Backpropagation for single and multilayer networks** should be understood in relation to the central problem of Module 07: A feedforward neural network is a composition of affine maps and non-linearities. Backpropagation applies the chain rule efficiently by propagating sensitivities from the output toward earlier layers and accumulating parameter gradients.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

For layer l:
$$
a^{(l)}=W^{(l)}h^{(l-1)}+b^{(l)},
\qquad h^{(l)}=\phi(a^{(l)}).
$$

For a scalar loss, define $\delta^{(l)}=\partial L/\partial a^{(l)}$. Then
$$
\frac{\partial L}{\partial W^{(l)}}=
\delta^{(l)}(h^{(l-1)})^\top,
\qquad
\delta^{(l-1)}=(W^{(l)})^\top\delta^{(l)}\odot\phi'(a^{(l-1)}).
$$

### How to reason through the topic

For a one-hidden-unit network $h=\sigma(wx)$ and output $\hat y=vh$, the derivative of squared error is a product of local derivatives: $\partial L/\partial v=(\hat y-y)h$ and $\partial L/\partial w=(\hat y-y)v h(1-h)x$.

### Practical verification

Implement a tiny network using NumPy and compare each parameter gradient against PyTorch autograd and finite differences. Test batch and single-example cases separately.

### Misconceptions to avoid

Backpropagation is a gradient-computation algorithm, not an optimizer. Gradients must be accumulated correctly across a batch. In-place operations can invalidate saved tensors. A wrong reduction (sum versus mean) changes gradient scale.

### Exercises

1. Give a precise definition of **Backpropagation for single and multilayer networks** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 07 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
