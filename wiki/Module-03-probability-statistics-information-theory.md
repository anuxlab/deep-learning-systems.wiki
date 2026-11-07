# Module 03: Probability, Statistics and Information Theory

**Level:** Foundation  
**Scope:** Essential Foundation  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of probability, statistics and information theory through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Derive likelihood for a simple classifier.
- Explain entropy, cross-entropy and KL divergence.
- Connect probabilistic assumptions to generative objectives.

## Detailed topic and subtopic checklist
- [ ] Events, sample spaces, conditional probability and Bayes' theorem
- [ ] Discrete/continuous variables; PMF, PDF and CDF
- [ ] Expectation, variance, covariance and independence
- [ ] Joint, marginal and conditional distributions
- [ ] Bernoulli, categorical, binomial, Gaussian and uniform distributions
- [ ] Sampling, Monte Carlo estimation and maximum likelihood
- [ ] Entropy, cross-entropy, KL divergence and mutual information
- [ ] Conditional entropy and Jensen's inequality
- [ ] Log-likelihood and probabilistic classification losses

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Compute expectations on toy distributions.
- Derive BCE from Bernoulli likelihood.
- Implement stable entropy and KL calculations.

## Critical interpretation
Probability describes uncertainty; information theory quantifies uncertainty and distribution mismatch.

## Advanced extensions
Variational inference, Bayesian neural networks and calibration.

## Suggested deliverables
- Concept summary and notation table.
- Mathematical derivation and worked numerical example.
- Architecture or computational-flow diagram.
- Focused notebook with incremental cells.
- Tests or numerical checks for the core operation.
- Short experiment report with limitations.
- References to authoritative sources.

## Completion checklist
- [ ] I can explain the motivation without code.
- [ ] I can define the symbols and tensor dimensions.
- [ ] I can derive or explain the central equations.
- [ ] I have solved a small numerical example.
- [ ] I have implemented the core mechanism where appropriate.
- [ ] I have checked outputs, gradients or invariants.
- [ ] I have interpreted experiments and limitations.
- [ ] I have separated course material from extensions.
