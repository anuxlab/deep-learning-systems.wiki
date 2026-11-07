# Curriculum Map

| Part | Modules | Learning focus |
|---|---:|---|
| I | 01–05 | Mathematical and theoretical foundations |
| II | 06–10 | Learning, optimization and generalization |
| III | 11–15 | Core neural architectures |
| IV | 16–20 | Representation and generative learning |
| V | 21–23 | Specialized and modern deep learning |
| VI | 24 | Evaluation, explainability, robustness and efficiency |

## Master module index
1. Linear Algebra, Vector Spaces and Tensor Mathematics
2. Calculus, Multivariable Calculus and Matrix Differentiation
3. Probability, Statistics and Information Theory
4. Biological Neurons, MP Neurons and Perceptrons
5. Activation Functions, Neural Network Units and Expressivity
6. Loss Functions, Gradient Descent and Empirical Risk Minimization
7. Feedforward Neural Networks and Backpropagation
8. Deep Network Optimization and Loss Landscapes
9. Weight Initialization, Normalization and Gradient Flow
10. Regularization, Generalization and Learning Theory
11. Convolutional Neural Networks and Advanced CNN Architectures
12. Recurrent Neural Networks, LSTM and GRU
13. Sequence-to-Sequence Learning and Attention Mechanisms
14. Transformer Architecture and Attention Mechanisms
15. Positional Encoding and Modern Attention Variants
16. Autoencoders and Representation Learning
17. Self-Supervised, Contrastive and Metric Learning
18. Variational Autoencoders and Probabilistic Generative Models
19. Generative Adversarial Networks and Variants
20. Diffusion Models and Denoising Diffusion Probabilistic Models
21. Graph Neural Networks and Graph Convolutional Networks
22. Transfer Learning, Domain Adaptation and Foundation Models
23. Large Language Models and Multimodal Deep Learning
24. Evaluation, Explainability, Robustness and Efficient Deep Learning

## Dependency sketch
```mermaid
flowchart TD
 A[Linear Algebra] --> D[Neural Units]
 B[Calculus] --> E[Losses and Backpropagation]
 C[Probability and Information Theory] --> F[Probabilistic Generative Models]
 D --> G[MLP and Expressivity]
 E --> H[Optimization and Generalization]
 G --> H
 H --> I[CNN and RNN]
 I --> J[Seq2Seq and Attention]
 J --> K[Transformers]
 K --> L[LLMs and Multimodal Models]
 F --> M[VAE, GAN and Diffusion]
 A --> N[GNN]
 H --> O[Evaluation and Reliability]
```

Modules 1–3 support almost all later modules. Module 24 should be revisited throughout the course rather than postponed until the end.
