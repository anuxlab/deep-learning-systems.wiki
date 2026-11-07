# 06A — Loss Functions: Regression, Classification and Surrogate Objectives

<sub>Focused study page · Parent: [[Module-06|Module 06]]</sub>

## Starting point

This focused chapter develops one part of **Loss Functions, Gradient Descent and Empirical Risk Minimization**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Choose objectives according to the prediction task and understand why differentiable surrogate losses are used in gradient-based learning.

## Mathematical formulation

MSE and MAE:
$$L_{MSE}=\frac1N\sum_i(y_i-\hat y_i)^2,\quad
L_{MAE}=\frac1N\sum_i|y_i-\hat y_i|.$$

Huber loss:
$$L_\delta(r)=
\begin{cases}\frac12r^2,&|r|\leq\delta\\
\delta(|r|-\frac12\delta),&|r|>\delta.
\end{cases}$$

Binary cross-entropy:
$$L=-y\log p-(1-y)\log(1-p).$$

## Worked example and intuition

For residuals 1 and 3, MSE is (1+9)/2=5 while MAE is (1+3)/2=2. The squared loss penalizes the larger residual more strongly.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Prediction task] --> B{Target type}
 B --> C[Continuous target]
 B --> D[Binary class]
 B --> E[Categorical class]
 C --> F[MSE / MAE / Huber]
 D --> G[Binary cross entropy]
 E --> H[Categorical cross entropy]
```

## Practical implementation and verification

Compute each loss for hand-worked examples. Plot loss and derivative against residual. Compare robustness to an outlier.

## Common misconceptions and failure modes

Loss and metric are not identical. Cross-entropy expects compatible logits/probabilities depending on the API. Class imbalance may require weighting or a different evaluation protocol.

## Further study and research extensions

Study focal loss, class-balanced losses, ranking losses, robust losses and calibration-aware objectives.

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
