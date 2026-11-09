# Curriculum Map

The full curriculum: six parts, 24 modules and the original **244 lesson topics**. Every topic is taught inside its module chapter — the lists below are a checklist of what each chapter covers.

## Part 1 · Mathematical foundations

### [Module 01 — Linear Algebra, Vector Spaces and Tensor Mathematics](/anuxlab/deep-learning-systems/wiki/Module-01)

*Foundational · 6–8 hours*

<details>
<summary>Topics covered (9)</summary>

1. Scalars, vectors, matrices and tensors; dimensions, shapes, indexing and broadcasting
2. Vector operations, dot/inner products and matrix multiplication
3. L1, L2 and Frobenius norms; distances, orthogonality and projections
4. Linear independence, span, basis, rank, null space and column space
5. Linear transformations, composition and change of basis
6. Eigenvalues, eigenvectors, diagonalization and spectral intuition
7. SVD and low-rank approximation
8. Positive-definite and positive-semidefinite matrices
9. Tensor contractions and neural-network tensor layouts

→ Read: [Module-01](/anuxlab/deep-learning-systems/wiki/Module-01#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-01#conceptual-questions-and-answers)

</details>

### [Module 02 — Calculus, Multivariable Calculus and Automatic Differentiation](/anuxlab/deep-learning-systems/wiki/Module-02)

*Foundational · 7–9 hours*

<details>
<summary>Topics covered (10)</summary>

1. Limits, continuity and differentiability
2. Derivative rules and chain rule
3. Partial, directional and total derivatives
4. Gradients and level sets
5. Jacobians and vector-valued functions
6. Hessians, curvature and Taylor approximation
7. Computational graphs and reverse-mode autodiff
8. Vector-Jacobian and Jacobian-vector products
9. Matrix differentiation and shape-aware derivatives
10. Finite-difference gradient checks

→ Read: [Module-02](/anuxlab/deep-learning-systems/wiki/Module-02#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-02#conceptual-questions-and-answers)

</details>

### [Module 03 — Probability, Statistics and Information Theory](/anuxlab/deep-learning-systems/wiki/Module-03)

*Foundational · 8–10 hours*

<details>
<summary>Topics covered (9)</summary>

1. Events, sample spaces, conditional probability and Bayes' theorem
2. Discrete/continuous variables; PMF, PDF and CDF
3. Expectation, variance, covariance and independence
4. Joint, marginal and conditional distributions
5. Bernoulli, categorical, binomial, Gaussian and uniform distributions
6. Sampling, Monte Carlo estimation and maximum likelihood
7. Entropy, cross-entropy, KL divergence and mutual information
8. Conditional entropy and Jensen's inequality
9. Log-likelihood and probabilistic classification losses

→ Read: [Module-03](/anuxlab/deep-learning-systems/wiki/Module-03#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-03#conceptual-questions-and-answers)

</details>

## Part 2 · Neural network fundamentals

### [Module 04 — Biological Neurons, McCulloch–Pitts Neurons and Perceptrons](/anuxlab/deep-learning-systems/wiki/Module-04)

*Beginner · 5–6 hours*

<details>
<summary>Topics covered (10)</summary>

1. Biological neuron: dendrites, soma, axon and synapse
2. Excitatory and inhibitory inputs
3. McCulloch–Pitts threshold neuron
4. Boolean functions AND, OR, NOT, NAND and NOR
5. Geometric decision boundaries and hyperplanes
6. Perceptron with real-valued inputs, weights and bias
7. Perceptron learning algorithm
8. Linear separability and single-perceptron limitations
9. XOR as a non-linearly separable example
10. Vector form of input, weights and bias

→ Read: [Module-04](/anuxlab/deep-learning-systems/wiki/Module-04#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-04#conceptual-questions-and-answers)

</details>

### [Module 05 — Activation Functions, Neural Network Units and Expressivity](/anuxlab/deep-learning-systems/wiki/Module-05)

*Beginner–Intermediate · 6–7 hours*

<details>
<summary>Topics covered (9)</summary>

1. Linear, step and sigmoid units
2. Tanh, ReLU, Leaky ReLU, PReLU, ELU, GELU, SiLU/Swish and Mish
3. Softmax and probabilistic outputs
4. Pre-activation and post-activation
5. Derivatives and saturation
6. Composition of nonlinear functions
7. Decision regions from hidden layers
8. Universal approximation theorem: statement, intuition and limitations
9. Depth versus width and representation capacity

→ Read: [Module-05](/anuxlab/deep-learning-systems/wiki/Module-05#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-05#conceptual-questions-and-answers)

</details>

### [Module 06 — Loss Functions, Gradient Descent and Empirical Risk Minimization](/anuxlab/deep-learning-systems/wiki/Module-06)

*Intermediate · 7–8 hours*

<details>
<summary>Topics covered (9)</summary>

1. Prediction, target, residual and objective
2. 0–1 loss and differentiable surrogate losses
3. MSE, MAE and Huber regression losses
4. Binary and categorical cross-entropy
5. Sigmoid, softmax and negative log-likelihood
6. Empirical versus population risk
7. Batch, stochastic and mini-batch gradient descent
8. Learning rate and convergence
9. Feature scaling and conditioning

→ Read: [Module-06](/anuxlab/deep-learning-systems/wiki/Module-06#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-06#conceptual-questions-and-answers)

</details>

### [Module 07 — Feedforward Neural Networks and Backpropagation](/anuxlab/deep-learning-systems/wiki/Module-07)

*Intermediate · 8–10 hours*

<details>
<summary>Topics covered (9)</summary>

1. Layers, neurons, weights, biases and hidden representations
2. Forward propagation: scalar and vectorized
3. Computational graphs and chain-rule derivation
4. Backpropagation for single and multilayer networks
5. Gradients for weights, biases and activations
6. Batch vectorization and matrix-form derivation
7. XOR with hidden layers
8. Regression and classification output layers
9. Training loop and gradient checking

→ Read: [Module-07](/anuxlab/deep-learning-systems/wiki/Module-07#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-07#conceptual-questions-and-answers)

</details>

## Part 3 · Training deep networks

### [Module 08 — Deep Network Optimization and Loss Landscapes](/anuxlab/deep-learning-systems/wiki/Module-08)

*Intermediate–Advanced · 8–10 hours*

<details>
<summary>Topics covered (9)</summary>

1. Local/global minima, saddle points, plateaus and cliffs
2. Convexity, concavity and non-convex objectives
3. Loss contours, curvature and ill-conditioning
4. Batch GD, SGD and mini-batch SGD
5. Momentum and Nesterov
6. AdaGrad, RMSProp, Adam and AdamW
7. Lion, Sophia and Muon as newer optimizer families
8. Learning-rate schedules, warm-up and cosine decay
9. Gradient clipping and optimizer diagnostics

→ Read: [Module-08](/anuxlab/deep-learning-systems/wiki/Module-08#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-08#conceptual-questions-and-answers)

</details>

### [Module 09 — Weight Initialization, Normalization and Gradient Flow](/anuxlab/deep-learning-systems/wiki/Module-09)

*Intermediate · 6–7 hours*

<details>
<summary>Topics covered (9)</summary>

1. Zero/random initialization and symmetry breaking
2. Xavier/Glorot, He/Kaiming and LeCun initialization
3. Forward activation and backward gradient variance
4. Vanishing/exploding signal propagation
5. BatchNorm: batch statistics, running statistics, gamma and beta
6. LayerNorm and normalization axes
7. GroupNorm, InstanceNorm and RMSNorm
8. Train/evaluation behaviour and small-batch issues
9. Residual connections and identity gradient paths

→ Read: [Module-09](/anuxlab/deep-learning-systems/wiki/Module-09#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-09#conceptual-questions-and-answers)

</details>

### [Module 10 — Regularization, Generalization and Learning Theory](/anuxlab/deep-learning-systems/wiki/Module-10)

*Intermediate · 8–9 hours*

<details>
<summary>Topics covered (10)</summary>

1. Train/validation/test splits and data leakage
2. Underfitting, overfitting and generalization gap
3. Bias–variance trade-off
4. L1/L2 penalties and weight decay
5. Dropout and stochastic regularization
6. Geometric, colour, noise and elastic augmentation
7. Label smoothing, input noise and parameter sharing
8. Early stopping and ensembles
9. Mixup, CutMix, RandAugment, AutoAugment and DropPath
10. ERM, model capacity, VC dimension (conceptual), overparameterization and double descent

→ Read: [Module-10](/anuxlab/deep-learning-systems/wiki/Module-10#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-10#conceptual-questions-and-answers)

</details>

## Part 4 · Core architectures

### [Module 11 — Convolutional Neural Networks and Advanced CNN Architectures](/anuxlab/deep-learning-systems/wiki/Module-11)

*Intermediate · 9–10 hours*

<details>
<summary>Topics covered (13)</summary>

1. Fully connected versus convolutional models
2. Image grids, channels, filters and feature maps
3. 1D, 2D and 3D convolution
4. Kernel size, stride, padding, dilation and output sizes
5. Receptive field and parameter count
6. Max/average pooling and downsampling
7. Flattening and classification heads
8. Convolution backprop and shared-filter gradient accumulation
9. Locality, weight sharing and translation equivariance
10. LeNet-5, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet
11. Depthwise separable convolution, MobileNet, ShuffleNet and ConvNeXt
12. 1D signals and 3D video/volumetric data
13. MNIST, CIFAR-10/100, ImageNet, COCO and PASCAL VOC

→ Read: [Module-11](/anuxlab/deep-learning-systems/wiki/Module-11#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-11#conceptual-questions-and-answers)

</details>

### [Module 12 — Recurrent Neural Networks, LSTM and GRU](/anuxlab/deep-learning-systems/wiki/Module-12)

*Intermediate · 8–9 hours*

<details>
<summary>Topics covered (11)</summary>

1. Sequential data, temporal dependence and variable length
2. Parameter sharing across time
3. Vanilla RNN equations and unrolled graph
4. Many-to-one, one-to-many and many-to-many
5. Character-level language modelling
6. Sequence loss and teacher forcing (extension)
7. BPTT and truncated BPTT
8. Vanishing/exploding gradients and clipping
9. Bidirectional and stacked RNNs
10. LSTM cell/hidden state and forget/input/output gates
11. GRU update/reset gates and LSTM comparison

→ Read: [Module-12](/anuxlab/deep-learning-systems/wiki/Module-12#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-12#conceptual-questions-and-answers)

</details>

### [Module 13 — Sequence-to-Sequence Learning and Attention Mechanisms](/anuxlab/deep-learning-systems/wiki/Module-13)

*Intermediate · 6–7 hours*

<details>
<summary>Topics covered (9)</summary>

1. Encoder–decoder architecture and fixed-context bottleneck
2. Variable-length input/output sequences
3. Machine translation pipeline
4. Teacher forcing and inference decoding
5. Greedy decoding and beam search (extension)
6. Attention scores, alignment weights and context vectors
7. Additive and dot-product attention
8. RNN attention and image captioning with attention
9. Alternative image-captioning modelling choices

→ Read: [Module-13](/anuxlab/deep-learning-systems/wiki/Module-13#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-13#conceptual-questions-and-answers)

</details>

### [Module 14 — Transformer Architecture and Self-Attention](/anuxlab/deep-learning-systems/wiki/Module-14)

*Advanced · 10–12 hours*

<details>
<summary>Topics covered (11)</summary>

1. Tokenization overview and embeddings
2. Queries, keys and values
3. Scaled dot-product self-attention
4. Attention scores and softmax
5. Permutation equivariance without positional information
6. Causal and padding masks
7. Multi-head attention: split, parallel heads, concatenate, output projection
8. Position-wise feed-forward network
9. Residual connections and normalization
10. Encoder/decoder blocks and cross-attention
11. Autoregressive versus bidirectional patterns

→ Read: [Module-14](/anuxlab/deep-learning-systems/wiki/Module-14#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-14#conceptual-questions-and-answers)

</details>

### [Module 15 — Positional Encoding and Modern Attention Variants](/anuxlab/deep-learning-systems/wiki/Module-15)

*Advanced · 7–8 hours*

<details>
<summary>Topics covered (10)</summary>

1. Why content-only self-attention lacks sequence order
2. Constant and one-hot positional representations
3. Learned positional embeddings
4. Sinusoidal encoding and frequency interpretation
5. Relative positions: Transformer-XL and Shaw
6. T5 relative position bias
7. DeBERTa disentangled attention
8. RoPE
9. ALiBi
10. Context length and position extrapolation

→ Read: [Module-15](/anuxlab/deep-learning-systems/wiki/Module-15#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-15#conceptual-questions-and-answers)

</details>

## Part 5 · Representation and generative learning

### [Module 16 — Autoencoders and Representation Learning](/anuxlab/deep-learning-systems/wiki/Module-16)

*Intermediate · 6–7 hours*

<details>
<summary>Topics covered (10)</summary>

1. Encoder, latent representation and decoder
2. Undercomplete and overcomplete autoencoders
3. MSE and BCE reconstruction losses
4. Bottleneck dimension and capacity
5. L2 regularization and tied weights
6. Denoising autoencoders
7. Gaussian and salt-and-pepper corruption
8. Sparse autoencoders and average activation
9. Target sparsity and KL penalty
10. Reconstruction quality versus semantic usefulness

→ Read: [Module-16](/anuxlab/deep-learning-systems/wiki/Module-16#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-16#conceptual-questions-and-answers)

</details>

### [Module 17 — Self-Supervised, Contrastive and Metric Learning](/anuxlab/deep-learning-systems/wiki/Module-17)

*Advanced · 8–9 hours*

<details>
<summary>Topics covered (9)</summary>

1. Supervised, unsupervised and self-supervised distinctions
2. Pretext tasks and proxy objectives
3. Positive/negative pairs and similarity functions
4. Embedding normalization and temperature
5. Contrastive loss and InfoNCE
6. Siamese/twin-tower networks
7. Triplet loss, anchor/positive/negative and margin
8. SimCLR and MoCo mechanisms
9. Linear-probe and kNN-probe evaluation

→ Read: [Module-17](/anuxlab/deep-learning-systems/wiki/Module-17#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-17#conceptual-questions-and-answers)

</details>

### [Module 18 — Variational Autoencoders and Probabilistic Generative Models](/anuxlab/deep-learning-systems/wiki/Module-18)

*Advanced · 9–10 hours*

<details>
<summary>Topics covered (9)</summary>

1. Generative/discriminative and supervised/unsupervised learning
2. Bayes rule and latent-variable models
3. Prior, likelihood, posterior and approximate posterior
4. Encoder parameterization
5. Reparameterization trick
6. Maximum likelihood and intractable marginal likelihood
7. KL divergence and reconstruction term
8. ELBO derivation and interpretation
9. Fully connected VAE and latent sampling

→ Read: [Module-18](/anuxlab/deep-learning-systems/wiki/Module-18#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-18#conceptual-questions-and-answers)

</details>

### [Module 19 — Generative Adversarial Networks and Variants](/anuxlab/deep-learning-systems/wiki/Module-19)

*Advanced · 9–10 hours*

<details>
<summary>Topics covered (12)</summary>

1. Generator and discriminator/critic
2. Minimax objective and alternating updates
3. Non-saturating generator objective
4. Optimal discriminator and density-ratio intuition
5. JS/KL divergence connections
6. Vanishing gradients and instability
7. DC-GAN: convolution, transposed convolution and normalization
8. ReLU, LeakyReLU and Tanh
9. Mode collapse and non-convergence
10. Minibatch discrimination and Unrolled GAN
11. Wasserstein objective and gradient penalty
12. Conditional GAN and label-conditioned generation

→ Read: [Module-19](/anuxlab/deep-learning-systems/wiki/Module-19#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-19#conceptual-questions-and-answers)

</details>

### [Module 20 — Diffusion Models and Denoising Diffusion Probabilistic Models](/anuxlab/deep-learning-systems/wiki/Module-20)

*Advanced · 10–12 hours*

<details>
<summary>Topics covered (13)</summary>

1. Generative modelling and denoising viewpoint
2. Forward noising Markov chain
3. Gaussian transition kernels
4. Variance-preserving process and beta schedule
5. Alpha and cumulative alpha products
6. Closed-form q(x_t|x_0) and reparameterization
7. Linear and cosine schedules
8. Reverse Gaussian transitions
9. Noise prediction epsilon_theta and MSE objective
10. Training versus sampling algorithms
11. Timestep embeddings and time-conditioned U-Net
12. Skip connections and low-resolution attention
13. EMA and applications

→ Read: [Module-20](/anuxlab/deep-learning-systems/wiki/Module-20#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-20#conceptual-questions-and-answers)

</details>

## Part 6 · Specialised, modern and responsible deep learning

### [Module 21 — Graph Neural Networks and Graph Convolutional Networks](/anuxlab/deep-learning-systems/wiki/Module-21)

*Advanced · 8–9 hours*

<details>
<summary>Topics covered (11)</summary>

1. Nodes, edges, directed/undirected and weighted graphs
2. Adjacency, degree and node features
3. Node-, edge- and graph-level tasks
4. Permutation invariance/equivariance
5. Limitations of flattening graph structure
6. Message passing: message, aggregation and update
7. Sum, mean and max aggregation
8. K-hop neighbourhood
9. Basic GNN layer
10. GCN self-loops and degree normalization
11. Numerical GCN example and applications

→ Read: [Module-21](/anuxlab/deep-learning-systems/wiki/Module-21#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-21#conceptual-questions-and-answers)

</details>

### [Module 22 — Transfer Learning, Domain Adaptation and Foundation Models](/anuxlab/deep-learning-systems/wiki/Module-22)

*Intermediate · 6–7 hours*

<details>
<summary>Topics covered (9)</summary>

1. Pretraining and downstream adaptation
2. Feature extraction versus fine-tuning
3. Frozen layers and gradual unfreezing
4. Domain shift and source/target distributions
5. Catastrophic forgetting
6. Linear probing and few-shot evaluation
7. Foundation model concept and broad pretraining
8. Adapters, LoRA and QLoRA
9. Data, compute and evaluation considerations

→ Read: [Module-22](/anuxlab/deep-learning-systems/wiki/Module-22#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-22#conceptual-questions-and-answers)

</details>

### [Module 23 — Large Language Models and Multimodal Deep Learning](/anuxlab/deep-learning-systems/wiki/Module-23)

*Advanced · 10–12 hours*

<details>
<summary>Topics covered (12)</summary>

1. Word/subword/byte tokenization
2. Vocabulary, token IDs, embeddings and position
3. Autoregressive next-token prediction
4. Encoder-only, decoder-only and encoder–decoder families
5. Pretraining objectives and data pipelines
6. Context windows, causal masks and KV cache
7. Instruction tuning and supervised fine-tuning
8. Preference optimization concepts
9. Efficient attention and grouped-query attention
10. Vision-language models and image-text alignment
11. Multimodal tokens, cross-attention and shared spaces
12. Evaluation, hallucination, bias, privacy and safety

→ Read: [Module-23](/anuxlab/deep-learning-systems/wiki/Module-23#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-23#conceptual-questions-and-answers)

</details>

### [Module 24 — Evaluation, Explainability, Robustness and Efficient Deep Learning](/anuxlab/deep-learning-systems/wiki/Module-24)

*Intermediate–Advanced · 9–10 hours*

<details>
<summary>Topics covered (12)</summary>

1. Splits, leakage prevention and dataset documentation
2. Classification: accuracy, precision, recall, F1, ROC-AUC, PR-AUC
3. Regression: MAE, MSE, RMSE and R-squared
4. Confusion matrix, thresholds and imbalance
5. Calibration and uncertainty
6. Baselines, ablations and statistical variability
7. Saliency, Grad-CAM, Integrated Gradients and SHAP
8. Adversarial examples and adversarial training
9. Distribution shift and OOD detection
10. Parameters, FLOPs/MACs, latency, throughput and memory
11. Mixed precision, accumulation and checkpointing
12. Pruning, quantization, distillation and deployment

→ Read: [Module-24](/anuxlab/deep-learning-systems/wiki/Module-24#core-concepts-and-derivations) · [Q&A](/anuxlab/deep-learning-systems/wiki/Module-24#conceptual-questions-and-answers)

</details>
