# Cross-Module Concept Map

This page is the navigation layer for concepts that appear across several architectures. The first module listed is the authoritative explanation; later modules should explain application-specific consequences rather than duplicate the full derivation.

| Shared concept | Primary explanation | Used in |
|---|---|---|
| Vectors, matrices, tensors, norms, SVD | [Module 01](Module-01) | MLP, CNN, attention, GNN, embeddings |
| Derivatives, Jacobians, chain rule, autodiff | [Module 02](Module-02) | Backpropagation, optimization, diffusion |
| Probability, likelihood, entropy, KL | [Module 03](Module-03) | Classification, VAE, GAN, diffusion, LLMs |
| Threshold units, perceptron, linear separability | [Module 04](Module-04) | Activation and network expressivity |
| Activation functions and softmax | [Module 05](Module-05) | MLP, CNN, RNN, Transformer, GAN |
| Losses, ERM and gradient descent | [Module 06](Module-06) | All trained architectures |
| Forward propagation and backpropagation | [Module 07](Module-07) | CNN, RNN, attention, generative models |
| Optimizers, curvature, schedules, clipping | [Module 08](Module-08) | All deep networks |
| Initialization, normalization, residual paths | [Module 09](Module-09) | CNN, GAN, Transformer, diffusion U-Net |
| Regularization, augmentation, generalization | [Module 10](Module-10) | Supervised, self-supervised and transfer learning |
| Convolution and receptive fields | [Module 11](Module-11) | Vision, video, diffusion U-Net |
| Recurrence, BPTT, gates | [Module 12](Module-12) | Sequence modelling |
| Encoder–decoder attention | [Module 13](Module-13) | Translation and sequence generation |
| Self-attention and Transformer blocks | [Module 14](Module-14) | LLMs, vision transformers, multimodal models |
| Position and relative distance | [Module 15](Module-15) | Long-context and sequence models |
| Reconstruction and latent representation | [Module 16](Module-16) | VAE and generative representation learning |
| Contrastive and metric objectives | [Module 17](Module-17) | Retrieval, multimodal alignment, transfer |
| ELBO and reparameterization | [Module 18](Module-18) | Probabilistic generation |
| Adversarial minimax learning | [Module 19](Module-19) | Generative modelling |
| Forward noising and reverse denoising | [Module 20](Module-20) | Image/audio/video generation |
| Graph message passing and GCN | [Module 21](Module-21) | Relational and scientific learning |
| Transfer and parameter-efficient adaptation | [Module 22](Module-22) | Foundation models and deployment |
| Tokenization, next-token training, multimodality | [Module 23](Module-23) | Language and multimodal applications |
| Evaluation, robustness and efficiency | [Module 24](Module-24) | Every model family |

## How to use this map

- If you need the derivation, go to the primary explanation.
- If you need an application, go to the consuming module.
- If a concept is missing, extend its authoritative page before creating a duplicate.
