# Module 03: Probability, Statistics and Information Theory

**Level:** Foundation  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Neural networks often produce probabilities, learn from uncertain observations and optimize likelihood-based objectives. Probability describes uncertainty, statistics describes data and estimation, and information theory quantifies uncertainty and dependence. These ideas explain softmax, cross-entropy, KL divergence and probabilistic generative models.

### How the ideas develop

Review random variables and common distributions, then conditional probability and Bayes rule. Move to expectation, variance, covariance and estimation. Finish with entropy, cross-entropy, KL divergence and mutual information.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Derive likelihood for a simple classifier.
- Explain entropy, cross-entropy and KL divergence.
- Connect probabilistic assumptions to generative objectives.

## Prerequisites and connections

Module 01 and Module 02 provide the mathematical notation and calculus used in probabilistic learning.

**Useful background**
- [[Module-01|Module 01: Linear Algebra and Tensor Mathematics]]
- [[Module-02|Module 02: Calculus and Matrix Differentiation]]

**Where these ideas are used next**
- [[Module-06|Module 06: Probabilistic Losses and Empirical Risk]]
- [[Module-18|Module 18: Variational Autoencoders]]
- [[Module-19|Module 19: Generative Adversarial Networks]]
- [[Module-20|Module 20: Diffusion Models]]

## Navigation
- [[Module-03-Lesson-Map|Lesson Map]]
- [[Module-03-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-03-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-03-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-03-Research-Extensions|Research Extensions]]
- [[Module-03-probability-statistics-information-theory|Master curriculum module specification]]

## Focused submodules and topic extensions

The pages below provide focused treatments of substantial concepts that benefit from a separate explanation.

- [[Module-03A-Probability-Distributions-and-Bayes|03A — Probability, Random Variables and Common Distributions]] — Introduces random variables, distributions and Bayes theorem.
- [[Module-03B-Joint-Conditional-Statistics-and-Estimation|03B — Joint Distributions, Covariance, Sampling and Maximum Likelihood]] — Develops joint and conditional distributions, covariance and estimation.
- [[Module-03C-Information-Theory-and-Probabilistic-Losses|03C — Entropy, Cross-Entropy, KL Divergence and Mutual Information]] — Connects entropy, cross-entropy, KL divergence and probabilistic losses.

## Topic-wise lessons
1. [[Module-03-Lesson-01|Events, sample spaces, conditional probability and Bayes' theorem]]
2. [[Module-03-Lesson-02|Discrete/continuous variables; PMF, PDF and CDF]]
3. [[Module-03-Lesson-03|Expectation, variance, covariance and independence]]
4. [[Module-03-Lesson-04|Joint, marginal and conditional distributions]]
5. [[Module-03-Lesson-05|Bernoulli, categorical, binomial, Gaussian and uniform distributions]]
6. [[Module-03-Lesson-06|Sampling, Monte Carlo estimation and maximum likelihood]]
7. [[Module-03-Lesson-07|Entropy, cross-entropy, KL divergence and mutual information]]
8. [[Module-03-Lesson-08|Conditional entropy and Jensen's inequality]]
9. [[Module-03-Lesson-09|Log-likelihood and probabilistic classification losses]]

## How to complete this module
1. Study the lessons in prerequisite order.
2. Write a notation sheet and derive central equations.
3. Solve at least one hand-worked example per major mechanism.
4. Implement core operations where appropriate.
5. Verify outputs and gradients.
6. Complete conceptual and coding exercises.
7. Record limitations and research extensions.

## Completion status
- [ ] Conceptual understanding
- [ ] Mathematical derivations
- [ ] Worked numerical examples
- [ ] NumPy implementation (where applicable)
- [ ] PyTorch implementation (where applicable)
- [ ] Tests and numerical verification
- [ ] Experiments and interpretation
- [ ] Revision and self-assessment


## Technical chapter

### 1. Why this area matters

Probability provides a language for uncertain data, model outputs and latent variables. Statistics explains estimation from samples. Information theory supplies entropy, cross-entropy and KL divergence, which appear directly in classification and generative learning objectives.

### 2. Core mathematical formulation

Bayes' rule:
$$
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}.
$$

Entropy and cross-entropy:
$$
H(P)=-\sum_x p(x)\log p(x),
\qquad
H(P,Q)=-\sum_x p(x)\log q(x).
$$

Kullback-Leibler divergence:
$$
D_{\mathrm{KL}}(P\|Q)=\sum_x p(x)\log\frac{p(x)}{q(x)}\geq 0.
$$

### 3. Worked reasoning example

For a binary label with true probability p=1 and predicted probability q=0.8, binary cross-entropy is $-\log(0.8)\approx0.223$. If q=0.2, it is $-\log(0.2)\approx1.609$. Confident wrong predictions are penalized more heavily.

### 4. Conceptual flow

```mermaid
flowchart LR
  A[Observed data] --> B[Likelihood]
  C[Prior belief] --> D[Bayes rule]
  B --> D
  D --> E[Posterior]
  E --> F[Prediction or inference]
```

### 5. Implementation and verification

Use numerically stable library losses that accept logits rather than manually applying sigmoid followed by logarithms. Distinguish population quantities from sample estimates and report uncertainty intervals when comparing models.

### 6. Common failure modes and misconceptions

Probability is not the same as a raw score or logit. KL divergence is asymmetric. Entropy depends on the logarithm base. Correlation does not imply causation. A model can be accurate but poorly calibrated.

### 7. Advanced and research directions

Explore calibration, proper scoring rules, mutual information, variational inference, Bayesian neural networks and uncertainty decomposition.

### 8. Suggested practical assignment

1. Reproduce the smallest mathematical example by hand.
2. Implement the central operation using NumPy.
3. Implement the same operation using PyTorch.
4. Compare outputs and gradients with numerical tolerances.
5. Change one assumption or hyperparameter and document what changes.
6. Record environment, random seed, data split, compute budget and limitations.

### 9. Completion criteria

- [ ] Explain the motivation and assumptions without notes.
- [ ] Derive the principal equations and define every symbol.
- [ ] Complete at least one worked numerical example.
- [ ] Trace tensor shapes through the computation.
- [ ] Implement and test the central mechanism.
- [ ] Explain at least two failure modes.
- [ ] Read one primary paper and summarize its contribution and limitations.


> **Content status:** This page now contains a technical chapter and a practical learning specification. The linked lesson pages provide focused subtopic treatment; experiments are not claimed complete until their result logs are added.
