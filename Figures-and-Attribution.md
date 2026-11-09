# Figures and Attribution

## Policy

- **Every embedded image is original.** Each was generated for this wiki by the scripts in the repository's `figures/` folder (`make_figs_1.py`, `make_figs_2.py`) using NumPy and Matplotlib. Quantities in the figures are *computed*, not drawn (SVD, a network trained with backprop, simulated double descent, signal propagation, and so on).
- **Diagrams** (architectures, flows, dependency graphs) are original Mermaid code in the page source. Where a diagram follows the structure of a published architecture, its caption names the paper (for example, Vaswani et al., 2017 for the Transformer block); the drawing itself is new.
- **No third-party images are copied into this repository.** Published figures are *linked* below with credit rather than embedded, because their licences vary.
- If you add a third-party image, follow the rules in [Contributing](/anuxlab/deep-learning-systems/wiki/Contribution-and-Wiki-Maintenance): record author, source URL, licence and any modifications in the table below, and only include material whose licence permits it.

## Embedded figures

| Figure | Module | Description | Origin |
|---|---|---|---|
| `images/m01_svd_geometry.png` | [01](/anuxlab/deep-learning-systems/wiki/Module-01) | Unit circle mapped to an ellipse by a matrix; singular vectors | original, `figures/make_figs_1.py` |
| `images/m01_lowrank.png` | [01](/anuxlab/deep-learning-systems/wiki/Module-01) | Singular spectrum and rank-k error (Eckart–Young) | original, `figures/make_figs_1.py` |
| `images/m03_kl_asymmetry.png` | [03](/anuxlab/deep-learning-systems/wiki/Module-03) | Asymmetry of KL divergence between two Gaussians | original, `figures/make_figs_1.py` |
| `images/m04_perceptron_xor.png` | [04](/anuxlab/deep-learning-systems/wiki/Module-04) | AND is linearly separable, XOR is not | original, `figures/make_figs_1.py` |
| `images/m05_activations.png` | [05](/anuxlab/deep-learning-systems/wiki/Module-05) | Activation functions and derivatives | original, `figures/make_figs_1.py` |
| `images/m06_losses.png` | [06](/anuxlab/deep-learning-systems/wiki/Module-06) | Regression losses and classification surrogates | original, `figures/make_figs_1.py` |
| `images/m07_xor_mlp.png` | [07](/anuxlab/deep-learning-systems/wiki/Module-07) | 2-3-1 network trained by backprop learns XOR | original, `figures/make_figs_1.py` |
| `images/m08_conditioning.png` | [08](/anuxlab/deep-learning-systems/wiki/Module-08) | GD vs heavy-ball momentum on an ill-conditioned quadratic | original, `figures/make_figs_1.py` |
| `images/m08_saddle_schedules.png` | [08](/anuxlab/deep-learning-systems/wiki/Module-08) | Saddle surface and learning-rate schedules | original, `figures/make_figs_1.py` |
| `images/m09_init_signal.png` | [09](/anuxlab/deep-learning-systems/wiki/Module-09) | Signal propagation under different initialisations | original, `figures/make_figs_2.py` |
| `images/m10_bias_variance_double_descent.png` | [10](/anuxlab/deep-learning-systems/wiki/Module-10) | Bias–variance trade-off and double descent | original, `figures/make_figs_2.py` |
| `images/m11_conv_filters.png` | [11](/anuxlab/deep-learning-systems/wiki/Module-11) | Sobel filters on a synthetic image | original, `figures/make_figs_2.py` |
| `images/m12_gradient_vanish.png` | [12](/anuxlab/deep-learning-systems/wiki/Module-12) | Gradient scale through a linear RNN | original, `figures/make_figs_2.py` |
| `images/m14_attention_mask.png` | [14](/anuxlab/deep-learning-systems/wiki/Module-14) | Bidirectional vs causal attention maps | original, `figures/make_figs_2.py` |
| `images/m15_positional_encoding.png` | [15](/anuxlab/deep-learning-systems/wiki/Module-15) | Sinusoidal positional encoding | original, `figures/make_figs_2.py` |
| `images/m19_optimal_discriminator.png` | [19](/anuxlab/deep-learning-systems/wiki/Module-19) | Optimal GAN discriminator | original, `figures/make_figs_2.py` |
| `images/m20_forward_diffusion.png` | [20](/anuxlab/deep-learning-systems/wiki/Module-20) | Forward diffusion schedules and noised data | original, `figures/make_figs_2.py` |
| `images/m21_oversmoothing.png` | [21](/anuxlab/deep-learning-systems/wiki/Module-21) | Over-smoothing in graph propagation | original, `figures/make_figs_2.py` |
| `images/m24_roc_pr_calibration.png` | [24](/anuxlab/deep-learning-systems/wiki/Module-24) | ROC, precision–recall and reliability diagrams | original, `figures/make_figs_2.py` |

To regenerate: `python3 figures/make_figs_1.py && python3 figures/make_figs_2.py` (requires `numpy` and `matplotlib`; images are written to `images/`).

## Recommended external visual resources (linked, not copied)

| Resource | Author / publisher | Useful for |
|---|---|---|
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Jay Alammar | step-by-step pictures of self-attention ([Module 14](/anuxlab/deep-learning-systems/wiki/Module-14)) |
| [What are diffusion models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) | Lilian Weng | diffusion derivations with diagrams ([Module 20](/anuxlab/deep-learning-systems/wiki/Module-20)) |
| [Neural networks (video series)](https://www.3blue1brown.com/topics/neural-networks) | 3Blue1Brown | visual intuition for networks and backprop ([Modules 05–07](/anuxlab/deep-learning-systems/wiki/Module-05)) |
| [Dive into Deep Learning](https://d2l.ai) | Zhang, Lipton, Li, Smola | interactive code and figures for most modules |
| [CS231n notes](https://cs231n.github.io) | Stanford University | convolutional networks ([Module 11](/anuxlab/deep-learning-systems/wiki/Module-11)) |
| [Distill](https://distill.pub) | various authors | interactive explanations (archived journal) |

Links were chosen for stability but external sites can move; report dead links via [Contributing](/anuxlab/deep-learning-systems/wiki/Contribution-and-Wiki-Maintenance).
