[[Module-03|Module 03 home]] | [[Module-03-Lesson-04|← Previous lesson]] | [[Module-03-Lesson-06|Next lesson →]]

# Lesson 05: Bernoulli, categorical, binomial, Gaussian and uniform distributions

**Parent module:** Module 03 — Probability, Statistics and Information Theory  
**Scope:** Essential Foundation

## Learning purpose
Understand this concept as part of the larger module. Begin with its motivation and prerequisite ideas before moving to equations or implementation.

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
Document the relevant equations and derive them step by step. Include at least one numerical example that can be checked manually. If the concept is not primarily mathematical, explain its algorithmic or architectural mechanism instead.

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
Consult the module references and the original/authoritative source for this topic. Add citations when this lesson is expanded into a full textbook page.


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
