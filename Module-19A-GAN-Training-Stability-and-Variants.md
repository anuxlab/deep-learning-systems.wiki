# GAN Training Stability and Major Variants

**Parent:** [[Module-19|Generative Adversarial Networks]]

## 1. Why GAN training is a game

The generator and discriminator optimize coupled objectives. A strong discriminator may saturate the original minimax generator loss; the non-saturating loss is commonly used to provide stronger gradients early in training.

## 2. Wasserstein objective

Wasserstein GAN replaces the classifier-style divergence objective with an approximation to the Earth Mover distance:
$$
\min_G\max_{D\in\mathcal{L}_1}
\mathbb E_{x\sim p_{data}}[D(x)]-
\mathbb E_{z\sim p_z}[D(G(z))].
$$
The critic is constrained to be 1-Lipschitz. WGAN-GP adds a gradient penalty:
$$
L_{GP}=\lambda\mathbb E_{\hat x}
(\|\nabla_{\hat x}D(\hat x)\|_2-1)^2.
$$

## 3. Important variants

- **DCGAN:** convolutional generator/discriminator design conventions.
- **Conditional GAN:** condition both generator and discriminator on labels or context.
- **WGAN/WGAN-GP:** improve the training signal and enforce a Lipschitz constraint.
- **Spectral normalization:** controls layer operator norms.
- **StyleGAN:** style-based generator with progressively structured control.

## 4. Training diagnostic flow

```mermaid
flowchart TD
  A[Train G and D alternately] --> B[Track losses and gradients]
  B --> C{D dominates?}
  C -->|Yes| D[Adjust update ratio / objective]
  C -->|No| E{Low sample diversity?}
  E -->|Yes| F[Investigate mode collapse]
  E -->|No| G[Evaluate quality and coverage]
  D --> A
  F --> A
  G --> H[Report metrics and samples]
```

## 5. Evaluation

Do not rely only on GAN loss. Use generated sample grids, FID/KID with a documented feature extractor, precision/recall for generative models and diversity diagnostics. Keep sample count and preprocessing identical across model comparisons.

## Primary reading

- Goodfellow et al. (2014), GAN: https://arxiv.org/abs/1406.2661
- Radford et al. (2015), DCGAN: https://arxiv.org/abs/1511.06434
- Arjovsky et al. (2017), WGAN: https://arxiv.org/abs/1701.07875
- Gulrajani et al. (2017), WGAN-GP: https://arxiv.org/abs/1704.00028

