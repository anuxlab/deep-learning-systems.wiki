[[Module-18|Module 18 home]] | [[Module-18-Lesson-02|← Previous lesson]] | [[Module-18-Lesson-04|Next lesson →]]

# Lesson 03: Prior, likelihood, posterior and approximate posterior

**Parent module:** Module 18 — Variational Autoencoders and Probabilistic Generative Models  
**Scope:** Course Core + Essential Foundation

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

[[Module-18|Module 18 home]] | [[Module-18-Lesson-02|← Previous lesson]] | [[Module-18-Lesson-04|Next lesson →]]


## Focused technical explanation

### Concept and role

**Prior, likelihood, posterior and approximate posterior** should be understood in relation to the central problem of Module 18: A variational autoencoder is a probabilistic latent-variable model. The encoder approximates a posterior distribution over latent variables; the decoder defines a likelihood. The evidence lower bound makes learning tractable when marginal likelihood integration is difficult.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

The marginal likelihood is
$$
\log p_\theta(x)=\log\int p_\theta(x\mid z)p(z)\,dz.
$$

The ELBO is
$$
\mathcal{L}_{ELBO}=
\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-D_{KL}(q_\phi(z\mid x)\|p(z)).
$$

The reparameterization trick uses $z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon$, with $\epsilon\sim\mathcal N(0,I)$.

### How to reason through the topic

For a one-dimensional Gaussian posterior with mean 0.5 and standard deviation 0.2, sample epsilon=1 to obtain z=0.7. The random variable epsilon is independent of model parameters, allowing gradients to flow through mu and sigma.

### Practical verification

Implement the encoder outputs as mu and logvar; sample with the reparameterization trick; compute reconstruction and KL terms separately; monitor both terms during training.

### Misconceptions to avoid

The KL term is not simply an arbitrary penalty; it regularizes the approximate posterior toward the prior. Posterior collapse can occur when the decoder ignores z. The ELBO sign convention varies between loss minimization and bound maximization.

### Exercises

1. Give a precise definition of **Prior, likelihood, posterior and approximate posterior** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 18 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
