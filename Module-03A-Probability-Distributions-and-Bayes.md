# 03A — Probability, Random Variables and Common Distributions

<sub>Focused study page · Parent: [[Module-03|Module 03]]</sub>

## Starting point

This focused chapter develops one part of **Probability, Statistics and Information Theory**. It begins with the meaning and motivation of the topic, then connects its notation to a practical deep-learning computation. Readers should keep track of the objects being transformed, the assumptions being made, and the dimensions of intermediate quantities. The aim here is to establish a reliable first understanding before moving to more advanced derivations and research extensions.

## Why this topic has its own page

Understand uncertainty, random variables and probability distributions that describe labels, noise, latent variables and predictive outputs.

## Mathematical formulation

Bayes' rule:
$$p(A\mid B)=\frac{p(B\mid A)p(A)}{p(B)}.$$

Expectation and variance:
$$\mathbb E[X]=\sum_x xp(x),\qquad
\operatorname{Var}(X)=\mathbb E[(X-\mathbb E X)^2].$$

For a Gaussian:
$$p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).$$

## Worked example and intuition

A disease test example: if prevalence is 1%, sensitivity 90% and false-positive rate 5%, posterior probability after a positive result is 0.009*? Compute using Bayes with numerator 0.01*0.9 and denominator 0.01*0.9+0.99*0.05, giving about 15.4%.

## Conceptual flowchart

```mermaid
flowchart TD
 A[Prior probability] --> C[Bayes rule]
 B[Likelihood from evidence] --> C
 C --> D[Posterior probability]
```

## Practical implementation and verification

Simulate Bernoulli, categorical and Gaussian samples. Estimate empirical mean/variance and compare with theoretical values. Compute conditional probabilities using contingency tables.

## Common misconceptions and failure modes

P(A given B) is not P(B given A). A PDF value is a density, not a probability at one point. Independence is a stronger claim than zero correlation.

## Further study and research extensions

Study conjugate priors, Bayesian inference, Monte Carlo sampling and uncertainty estimation.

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
