[[Module-03|Module 03 home]] | [[Module-03-Lesson-04|← Previous lesson]] | [[Module-03-Lesson-06|Next lesson →]]

# Lesson 05: Bernoulli, categorical, binomial, Gaussian and uniform distributions

**Parent module:** Module 03 — Probability, Statistics and Information Theory  

## Introduction: Bernoulli, categorical, binomial, Gaussian and uniform distributions

This lesson examines **Bernoulli, categorical, binomial, Gaussian and uniform distributions** as a building block of probability, statistics and information theory. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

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

[[Module-03|Module 03 home]] | [[Module-03-Lesson-04|← Previous lesson]] | [[Module-03-Lesson-06|Next lesson →]]


## Focused technical explanation

### Concept and role

**Bernoulli, categorical, binomial, Gaussian and uniform distributions** should be understood in relation to the central problem of Module 03: Probability provides a language for uncertain data, model outputs and latent variables. Statistics explains estimation from samples. Information theory supplies entropy, cross-entropy and KL divergence, which appear directly in classification and generative learning objectives.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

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

### How to reason through the topic

For a binary label with true probability p=1 and predicted probability q=0.8, binary cross-entropy is $-\log(0.8)\approx0.223$. If q=0.2, it is $-\log(0.2)\approx1.609$. Confident wrong predictions are penalized more heavily.

### Practical verification

Use numerically stable library losses that accept logits rather than manually applying sigmoid followed by logarithms. Distinguish population quantities from sample estimates and report uncertainty intervals when comparing models.

### Misconceptions to avoid

Probability is not the same as a raw score or logit. KL divergence is asymmetric. Entropy depends on the logarithm base. Correlation does not imply causation. A model can be accurate but poorly calibrated.

### Exercises

1. Give a precise definition of **Bernoulli, categorical, binomial, Gaussian and uniform distributions** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 03 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
