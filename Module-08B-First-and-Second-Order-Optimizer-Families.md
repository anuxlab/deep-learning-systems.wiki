# 08B — Optimizer Families: Momentum, Nesterov, AdaGrad, RMSProp, Adam and AdamW

<sub>Focused study page · Parent: [[Module-08|Module 08]]</sub>

## Starting point

This focused chapter develops one part of **Deep Network Optimization and Loss Landscapes**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Compare optimizers by the statistics they maintain and the way they scale or smooth gradients.

## Mathematical formulation

Momentum:
$$v_t=\beta v_{t-1}+g_t,\qquad \theta_t=\theta_{t-1}-\eta v_t.$$

Adam moments:
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,$$
$$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

Bias-corrected Adam:
$$\hat m_t=m_t/(1-\beta_1^t),\quad
\hat v_t=v_t/(1-\beta_2^t).$$

## Worked example and intuition

Given gradients 2 then 0, momentum with beta=0.9 retains part of the first update on the second step, while plain SGD would have zero second update. This illustrates accumulated direction.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Gradient g_t] --> B{Optimizer}
 B --> C[Momentum: velocity]
 B --> D[AdaGrad: cumulative squares]
 B --> E[RMSProp: moving square average]
 B --> F[Adam: first and second moments]
 F --> G[AdamW: decoupled weight decay]
 C --> H[Parameter update]
 D --> H
 E --> H
 F --> H
 G --> H
```

## Practical implementation and verification

Run each optimizer on the same convex toy problem and a small neural network. Control initialization, data order, learning-rate schedule and training budget.

## Common misconceptions and failure modes

AdamW is not merely Adam with L2 added to the loss; weight decay is decoupled from the adaptive gradient update. Hyperparameters and schedules matter.

## Further study and research extensions

Study Lion, Sophia, Muon, Shampoo, LAMB, Adafactor and second-order approximations. Treat newer optimizers as research extensions and verify current implementations.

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
