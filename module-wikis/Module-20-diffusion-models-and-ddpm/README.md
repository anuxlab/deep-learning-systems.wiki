# Module 20: Diffusion Models and DDPM

**Level:** Advanced  
**Scope:** Course Core + Essential Foundation  
**Status:** Planned — navigation and lesson specifications

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.

## Learning outcomes
- Derive the forward marginal.
- Explain noise prediction objective.
- Distinguish training noising from reverse sampling.

## Navigation
- [Lesson Map](Lesson-Map.md)
- [Important Lessons and Formula Checklist](Important-Lessons.md)
- [Numericals and Exercises](Numericals-and-Exercises.md)
- [Implementation Roadmap](Implementation-Roadmap.md)
- [Research Extensions](Research-Extensions.md)
- [Master curriculum module specification](../../wiki/Module-20-diffusion-models-ddpm.md)

## Topic-wise lessons
1. [Generative modelling and denoising viewpoint](lessons/Lesson-01.md)
2. [Forward noising Markov chain](lessons/Lesson-02.md)
3. [Gaussian transition kernels](lessons/Lesson-03.md)
4. [Variance-preserving process and beta schedule](lessons/Lesson-04.md)
5. [Alpha and cumulative alpha products](lessons/Lesson-05.md)
6. [Closed-form q(x_t|x_0) and reparameterization](lessons/Lesson-06.md)
7. [Linear and cosine schedules](lessons/Lesson-07.md)
8. [Reverse Gaussian transitions](lessons/Lesson-08.md)
9. [Noise prediction epsilon_theta and MSE objective](lessons/Lesson-09.md)
10. [Training versus sampling algorithms](lessons/Lesson-10.md)
11. [Timestep embeddings and time-conditioned U-Net](lessons/Lesson-11.md)
12. [Skip connections and low-resolution attention](lessons/Lesson-12.md)
13. [EMA and applications](lessons/Lesson-13.md)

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
