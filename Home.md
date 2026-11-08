# 🎓 Deep Learning Systems — A Learning Hub

A self-contained, beginner-to-advanced course in deep learning: **24 modules** that start from vectors and derivatives and arrive at Transformers, diffusion models, graph networks and large language models. Every chapter combines intuition, rigorous derivations (rendered LaTeX), hand-checked numerical examples, runnable code, diagrams and figures, pitfalls, and **conceptual questions with worked answers** at the end.

> Use the **sidebar** to jump to any module, or straight to its *Core derivations*, *Advanced topics* or *Q&A*.

## Start here

| If you are… | Do this |
|---|---|
| New to deep learning | Follow the [complete beginner path](Learning-Path#path-a--complete-beginner-14-weeks) from [Module 01](Module-01) |
| A practitioner who wants depth fast | Take the [practitioner fast track](Learning-Path#path-b--practitioner-fast-track-6-weeks) |
| Interested in generative models | See the [generative modelling track](Learning-Path#path-c--generative-modelling-track) |
| Working on language models | See the [sequence and NLP track](Learning-Path#path-d--sequence-and-nlp-track) |
| Preparing for interviews or exams | Read the [Question bank](Question-Bank) and the [Glossary](Glossary) |
| Unsure what depends on what | Open the [concept map](Cross-Module-Concept-Map) |

## How every chapter is organised

1. **Overview and learning goals** — what you will be able to do afterwards.
2. **Beginner: the big picture** — plain-language intuition and a diagram.
3. **Core concepts and derivations** — one subsection per curriculum topic, with the mathematics derived rather than asserted.
4. **Worked example** — numbers you can verify by hand (all were checked by script).
5. **Implementation** — short NumPy / PyTorch code.
6. **Advanced topics** — research-level extensions and open problems.
7. **Pitfalls and best practices** — common mistakes.
8. **Conceptual questions and answers** — collapsible answers; try before you peek.
9. **Sources and further reading** — primary papers and textbooks.

## Curriculum

### Part 1 · Mathematical foundations
| Module | Topic | Level | Time |
|---|---|---|---|
| [01](Module-01) | [Linear Algebra, Vector Spaces and Tensor Mathematics](Module-01) | Foundational | 6–8 hours |
| [02](Module-02) | [Calculus, Multivariable Calculus and Automatic Differentiation](Module-02) | Foundational | 7–9 hours |
| [03](Module-03) | [Probability, Statistics and Information Theory](Module-03) | Foundational | 8–10 hours |

### Part 2 · Neural network fundamentals
| Module | Topic | Level | Time |
|---|---|---|---|
| [04](Module-04) | [Biological Neurons, McCulloch–Pitts Neurons and Perceptrons](Module-04) | Beginner | 5–6 hours |
| [05](Module-05) | [Activation Functions, Neural Network Units and Expressivity](Module-05) | Beginner–Intermediate | 6–7 hours |
| [06](Module-06) | [Loss Functions, Gradient Descent and Empirical Risk Minimization](Module-06) | Intermediate | 7–8 hours |
| [07](Module-07) | [Feedforward Neural Networks and Backpropagation](Module-07) | Intermediate | 8–10 hours |

### Part 3 · Training deep networks
| Module | Topic | Level | Time |
|---|---|---|---|
| [08](Module-08) | [Deep Network Optimization and Loss Landscapes](Module-08) | Intermediate–Advanced | 8–10 hours |
| [09](Module-09) | [Weight Initialization, Normalization and Gradient Flow](Module-09) | Intermediate | 6–7 hours |
| [10](Module-10) | [Regularization, Generalization and Learning Theory](Module-10) | Intermediate | 8–9 hours |

### Part 4 · Core architectures
| Module | Topic | Level | Time |
|---|---|---|---|
| [11](Module-11) | [Convolutional Neural Networks and Advanced CNN Architectures](Module-11) | Intermediate | 9–10 hours |
| [12](Module-12) | [Recurrent Neural Networks, LSTM and GRU](Module-12) | Intermediate | 8–9 hours |
| [13](Module-13) | [Sequence-to-Sequence Learning and Attention Mechanisms](Module-13) | Intermediate | 6–7 hours |
| [14](Module-14) | [Transformer Architecture and Self-Attention](Module-14) | Advanced | 10–12 hours |
| [15](Module-15) | [Positional Encoding and Modern Attention Variants](Module-15) | Advanced | 7–8 hours |

### Part 5 · Representation and generative learning
| Module | Topic | Level | Time |
|---|---|---|---|
| [16](Module-16) | [Autoencoders and Representation Learning](Module-16) | Intermediate | 6–7 hours |
| [17](Module-17) | [Self-Supervised, Contrastive and Metric Learning](Module-17) | Advanced | 8–9 hours |
| [18](Module-18) | [Variational Autoencoders and Probabilistic Generative Models](Module-18) | Advanced | 9–10 hours |
| [19](Module-19) | [Generative Adversarial Networks and Variants](Module-19) | Advanced | 9–10 hours |
| [20](Module-20) | [Diffusion Models and Denoising Diffusion Probabilistic Models](Module-20) | Advanced | 10–12 hours |

### Part 6 · Specialised, modern and responsible deep learning
| Module | Topic | Level | Time |
|---|---|---|---|
| [21](Module-21) | [Graph Neural Networks and Graph Convolutional Networks](Module-21) | Advanced | 8–9 hours |
| [22](Module-22) | [Transfer Learning, Domain Adaptation and Foundation Models](Module-22) | Intermediate | 6–7 hours |
| [23](Module-23) | [Large Language Models and Multimodal Deep Learning](Module-23) | Advanced | 10–12 hours |
| [24](Module-24) | [Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) | Intermediate–Advanced | 9–10 hours |

## Conventions

- **Math** uses GitHub's LaTeX: inline `$x^2$` and display `$$ ... $$`. Notation is fixed across chapters — see the [cheat sheet](Mathematical-Foundations).
- **Diagrams** are Mermaid flowcharts (rendered natively by GitHub). **Figures** are original, computed with NumPy/Matplotlib; scripts are in the repository's `figures/` folder — see [Figures and attribution](Figures-and-Attribution).
- **Sources** are cited at the end of every chapter and aggregated in [References](References).
- **Code** is minimal and educational; always gradient-check new layers ([Module 02](Module-02)).

## About this wiki

The text, derivations and figures were rebuilt in this revision; see the [Changelog](CHANGELOG) for exactly what changed and why. Found an error? See [Contributing](Contribution-and-Wiki-Maintenance).
