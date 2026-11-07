# Module 20: Diffusion Models and DDPM

**Level:** Advanced  
**Scope:** Course Core + Essential Foundation  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of diffusion models and ddpm through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Derive the forward marginal.
- Explain noise prediction objective.
- Distinguish training noising from reverse sampling.

## Detailed topic and subtopic checklist
- [ ] Generative modelling and denoising viewpoint
- [ ] Forward noising Markov chain
- [ ] Gaussian transition kernels
- [ ] Variance-preserving process and beta schedule
- [ ] Alpha and cumulative alpha products
- [ ] Closed-form q(x_t|x_0) and reparameterization
- [ ] Linear and cosine schedules
- [ ] Reverse Gaussian transitions
- [ ] Noise prediction epsilon_theta and MSE objective
- [ ] Training versus sampling algorithms
- [ ] Timestep embeddings and time-conditioned U-Net
- [ ] Skip connections and low-resolution attention
- [ ] EMA and applications

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Visualize noising timesteps.
- Implement a DDPM objective.
- Sample from a small model and record cost.

## Critical interpretation
Sampling cost and noise schedule are important design trade-offs.

## Advanced extensions
DDIM, latent diffusion, classifier-free guidance, score matching and flow matching.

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
