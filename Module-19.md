# Module 19: Generative Adversarial Networks and Variants

**Level:** Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

A GAN trains a generator and discriminator in a coupled game. The generator attempts to produce realistic samples while the discriminator distinguishes generated samples from real data. This adversarial objective can produce sharp outputs but may be unstable and prone to mode collapse.

### How the ideas develop

Understand the minimax objective and non-saturating generator loss. Trace alternating updates and the role of discriminator capacity. Compare DCGAN design choices, conditional GANs and Wasserstein objectives, while tracking diversity and training stability.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Interpret minimax objective.
- Explain non-saturating objective.
- Describe mode collapse and Wasserstein motivation.

## Prerequisites and connections

Modules 03, 06–10 provide probability, adversarial objectives, backpropagation, optimization and normalization foundations.

**Useful background**
- [[Module-03|Module 03: Probability and Divergences]]
- [[Module-06|Module 06: Loss Functions]]
- [[Module-07|Module 07: Backpropagation]]
- [[Module-08|Module 08: Optimization]]
- [[Module-09|Module 09: Normalization]]

**Where these ideas are used next**
- [[Module-18|Module 18: Variational Autoencoders]]
- [[Module-20|Module 20: Diffusion Models]]
- [[Module-23|Module 23: Generative Models in Multimodal Learning]]

## Navigation
- [[Module-19-Lesson-Map|Lesson Map]]
- [[Module-19-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-19-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-19-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-19-Research-Extensions|Research Extensions]]
- [[Module-19-generative-adversarial-networks-variants|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-19-Lesson-01|Generator and discriminator/critic]]
2. [[Module-19-Lesson-02|Minimax objective and alternating updates]]
3. [[Module-19-Lesson-03|Non-saturating generator objective]]
4. [[Module-19-Lesson-04|Optimal discriminator and density-ratio intuition]]
5. [[Module-19-Lesson-05|JS/KL divergence connections]]
6. [[Module-19-Lesson-06|Vanishing gradients and instability]]
7. [[Module-19-Lesson-07|DC-GAN: convolution, transposed convolution and normalization]]
8. [[Module-19-Lesson-08|ReLU, LeakyReLU and Tanh]]
9. [[Module-19-Lesson-09|Mode collapse and non-convergence]]
10. [[Module-19-Lesson-10|Minibatch discrimination and Unrolled GAN]]
11. [[Module-19-Lesson-11|Wasserstein objective and gradient penalty]]
12. [[Module-19-Lesson-12|Conditional GAN and label-conditioned generation]]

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


## Independent deep-dive

- [[Module-19A-GAN-Training-Stability-and-Variants|GAN Training Stability and Variants]]

## Technical chapter

### 1. Why this area matters

A GAN trains a generator to produce samples and a discriminator to distinguish generated from real samples. The two-player game is not ordinary minimization of one fixed objective; the players' updates interact and can oscillate or collapse.

### 2. Core mathematical formulation

Original minimax objective:
$$
\min_G\max_D
\mathbb E_{x\sim p_{data}}[\log D(x)]
+\mathbb E_{z\sim p_z}[\log(1-D(G(z)))].
$$

The non-saturating generator objective is
$$
L_G=-\mathbb E_z[\log D(G(z))].
$$

### 3. Worked reasoning example

The generator maps noise z to a sample. The discriminator returns a probability-like score. Training alternates discriminator updates on real/fake examples with generator updates that improve discriminator scores on generated samples.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Noise z] --> B[Generator G]
  B --> C[Fake sample]
  D[Real data] --> E[Discriminator D]
  C --> E
  E --> F[Discriminator loss]
  F --> G[Update D]
  E --> H[Generator loss]
  H --> I[Update G]
```

### 5. Implementation and verification

Use separate optimizers and explicit gradient-freezing rules for alternating updates. Track discriminator accuracy, generator loss, sample diversity and fixed-noise visualizations.

### 6. Common failure modes and misconceptions

A low generator loss does not guarantee sample quality. Mode collapse reduces diversity. A discriminator that becomes too strong can provide weak generator gradients. GAN losses are not reliable standalone quality metrics.

### 7. Advanced and research directions

Study DCGAN, WGAN and WGAN-GP, conditional GANs, spectral normalization, StyleGAN, diffusion comparisons and precision/recall for generative models.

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
