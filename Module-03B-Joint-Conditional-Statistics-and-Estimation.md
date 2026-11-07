# 03B — Joint Distributions, Covariance, Sampling and Maximum Likelihood

<sub>Focused study page · Parent: [[Module-03|Module 03]]</sub>

## Starting point

This focused chapter develops one part of **Probability, Statistics and Information Theory**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand how multiple random variables interact and how model parameters are estimated from finite observations.

## Mathematical formulation

Covariance:
$$\operatorname{Cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)].$$

Joint and marginal distributions:
$$p(x)=\sum_y p(x,y),\qquad p(y\mid x)=\frac{p(x,y)}{p(x)}.$$

Maximum likelihood:
$$\hat\theta_{MLE}=\arg\max_\theta\sum_{i=1}^N\log p_\theta(x_i).$$

## Worked example and intuition

For observations (1,2), (2,4), (3,6), the variables are perfectly positively linearly related. Calculate sample covariance and correlation; then compare with a noisy version to see how association changes.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Population distribution] --> B[Sample data]
 B --> C[Estimate parameters]
 C --> D[Likelihood]
 D --> E[Maximum likelihood estimate]
 E --> F[Assess uncertainty]
```

## Practical implementation and verification

Generate data from a known Gaussian and estimate its mean and variance. Repeat sampling to observe estimator variability. Compare maximum-likelihood and unbiased variance estimators.

## Common misconceptions and failure modes

Sample estimates vary. Correlation is not causation. MLE can be biased in finite samples. Data leakage invalidates estimates of predictive performance.

## Further study and research extensions

Study confidence intervals, bootstrap, Bayesian estimation, Monte Carlo methods and concentration inequalities.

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
