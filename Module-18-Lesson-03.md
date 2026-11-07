[[Module-18|Module 18 home]] | [[Module-18-Lesson-02|← Previous lesson]] | [[Module-18-Lesson-04|Next lesson →]]

# Lesson 03: Prior, likelihood, posterior and approximate posterior

**Parent module:** Module 18 — Variational Autoencoders and Probabilistic Generative Models  

## Introduction: Prior, likelihood, posterior and approximate posterior

This lesson examines **Prior, likelihood, posterior and approximate posterior** as a building block of variational autoencoders and probabilistic generative models. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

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
