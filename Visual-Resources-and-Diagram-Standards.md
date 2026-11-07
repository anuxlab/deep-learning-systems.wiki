# Visual Resources, Diagram Standards and Attribution

## 1. Native diagrams first

The Wiki uses Mermaid for diagrams that explain a mechanism or data flow. These diagrams are authored in the repository, so they can be reviewed, versioned and corrected alongside the explanation.

Example:

```mermaid
flowchart TD
  A[Input] --> B[Representation]
  B --> C[Model]
  C --> D[Prediction]
  D --> E[Loss]
  E --> F[Gradient update]
  F --> C
```

GitHub documents Mermaid rendering in Wiki pages and Markdown files:
- GitHub, [Creating diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams)
- GitHub Blog, [Include diagrams in your Markdown files with Mermaid](https://github.blog/developer-skills/github/include-diagrams-markdown-files-mermaid/)

## 2. Mathematical notation

Use GitHub-supported MathJax delimiters:
- Inline: $$f(x)=Wx+b$$
- Display:

$$
\mathcal{L}(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell(f_\theta(x_i),y_i)
$$

Official reference: [GitHub — Writing mathematical expressions](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions).

Avoid custom macros, packages, `\begin{align}` environments when a simpler equation works, and HTML-based math. Keep equations self-contained and define symbols nearby.

## 3. When to use external images

Prefer original Mermaid diagrams for:
- algorithms and training pipelines;
- tensor/data flow;
- architecture blocks;
- forward/backward processes;
- decision trees and model comparisons.

Use external images only when the image adds information that is hard to reproduce as a diagram, such as a real dataset sample, a historical architecture illustration or a paper's empirical figure.

## 4. Image attribution rules

Every external image must include:
1. the original creator or paper authors;
2. the source page or DOI/arXiv URL;
3. license or reuse terms where available;
4. a caption explaining what the image illustrates;
5. a note if the image was modified.

Do not hotlink an image whose source, license or stable URL cannot be verified. Do not copy figures from papers merely because the PDF is publicly accessible; public access does not automatically grant figure-reuse rights.

## 5. Curated visual and architecture references

These are source pages to consult for original diagrams and figures. Prefer linking to the paper/source page unless the figure's reuse terms are clear.

- LeCun et al., [Gradient-Based Learning Applied to Document Recognition](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) — LeNet/CNN foundations.
- Krizhevsky et al., [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) — AlexNet.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — residual blocks.
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer architecture.
- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — diffusion process.
- Kipf & Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) — GCN.
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — image/text contrastive learning.

**Attribution policy:** The Mermaid diagrams authored in this Wiki are original explanatory diagrams. The external items above are references to source material, not images copied into the Wiki.
