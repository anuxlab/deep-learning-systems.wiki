# Mathematical Notation and Cheat Sheet

One page of notation and identities used throughout the wiki. Derivations are in [Module 01](/anuxlab/deep-learning-systems/wiki/Module-01), [02](/anuxlab/deep-learning-systems/wiki/Module-02) and [03](/anuxlab/deep-learning-systems/wiki/Module-03).

## Notation

| Symbol | Meaning |
|---|---|
| $`x,\ \mathbf{x},\ X`$ | scalar, vector, matrix/tensor (bold lower-case = column vector) |
| $`\mathbf{x}^\top\mathbf{y}`$ | dot product; $`\lVert\mathbf{x}\rVert_p`$ is the $`\ell_p`$ norm, $`\lVert A\rVert_F`$ Frobenius norm |
| $`A\odot B`$ | elementwise (Hadamard) product |
| $`W^{(\ell)},\mathbf{b}^{(\ell)}`$ | weights and bias of layer $`\ell`$ (shape $`n_\ell\times n_{\ell-1}`$) |
| $`\mathbf{z}^{(\ell)},\ \mathbf{a}^{(\ell)}`$ | pre-activation and post-activation: $`\mathbf{a}=\phi(\mathbf{z})`$ |
| $`\theta`$ | all trainable parameters; $`\eta`$ learning rate; $`\lambda`$ regularisation strength |
| $`L,\ \ell`$ | total loss, per-example loss |
| $`\nabla_\theta L`$ | gradient (same shape as $`\theta`$); $`J`$ Jacobian; $`H`$ Hessian |
| $`B,\ T,\ d,\ h`$ | batch size, sequence length, model width, number of heads |
| $`d_k,\ d_{ff}`$ | key/query width, feed-forward hidden width |
| $`\mathbb{E},\ \mathrm{Var},\ \mathrm{Cov}`$ | expectation, variance, covariance |
| $`p,\ q`$ | distributions; $`p_\theta`$ is a model |
| $`D_{KL}(p\Vert q)`$ | KL divergence; $`H(p)`$ entropy; $`H(p,q)`$ cross-entropy; $`I(X;Y)`$ mutual information |
| $`\sigma(\cdot)`$ | logistic sigmoid (not a standard deviation, unless written $`\sigma_i`$ for singular values or $`\sigma^2`$ for variance) |
| $`\mathcal{N}(\mu,\Sigma)`$ | Gaussian distribution |
| $`\mathbf{1}[\cdot]`$ | indicator function |
| $`\bar\alpha_t`$ | cumulative product of $`(1-\beta_s)`$ in diffusion models |

## Linear algebra

- $`(AB)^\top=B^\top A^\top`$; $`\ (AB)^{-1}=B^{-1}A^{-1}`$; $`\ \mathrm{tr}(AB)=\mathrm{tr}(BA)`$; $`\ \lVert A\rVert_F^2=\mathrm{tr}(A^\top A)`$.
- Eigendecomposition (symmetric): $`A=Q\Lambda Q^\top`$. SVD: $`A=U\Sigma V^\top`$, $`\ \sigma_i=\sqrt{\lambda_i(A^\top A)}`$.
- Best rank-$`k`$ approximation: truncate the SVD; error $`\sqrt{\sum_{i>k}\sigma_i^2}`$ (Frobenius).
- Condition number $`\kappa(A)=\sigma_{\max}/\sigma_{\min}`$. PSD $`\Leftrightarrow`$ all eigenvalues $`\ge0`$.
- Cauchy–Schwarz: $`\lvert\mathbf{x}^\top\mathbf{y}\rvert\le\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert`$.

## Calculus and gradients

| Function | Gradient |
|---|---|
| $`\mathbf{a}^\top\mathbf{x}`$ | $`\mathbf{a}`$ |
| $`\mathbf{x}^\top A\mathbf{x}`$ | $`(A+A^\top)\mathbf{x}`$ |
| $`\frac12\lVert X\mathbf{w}-\mathbf{y}\rVert^2`$ | $`X^\top(X\mathbf{w}-\mathbf{y})`$ |
| $`\lVert\mathbf{x}\rVert_2`$ | $`\mathbf{x}/\lVert\mathbf{x}\rVert_2`$ |
| $`Y=XW`$ with $`G=\partial L/\partial Y`$ | $`\partial L/\partial W=X^\top G,\ \ \partial L/\partial X=GW^\top`$ |
| softmax cross-entropy | $`\partial L/\partial\mathbf{z}=\mathbf{p}-\mathbf{y}`$ |
| sigmoid | $`\sigma'=\sigma(1-\sigma)`$ |
| $`\tanh`$ | $`1-\tanh^2`$ |

Chain rule: $`J_{g\circ f}=J_gJ_f`$. Taylor: $`f(\mathbf{x}+\mathbf{\delta})\approx f+\nabla f^\top\mathbf{\delta}+\frac12\mathbf{\delta}^\top H\mathbf{\delta}`$.

## Probability and information

- Bayes: $`P(A\mid B)=P(B\mid A)P(A)/P(B)`$. Var$`(X)=\mathbb{E}[X^2]-(\mathbb{E}X)^2`$.
- $`H(p,q)=H(p)+D_{KL}(p\Vert q)`$; $`\ D_{KL}\ge0`$ (Jensen). $`I(X;Y)=D_{KL}(p(x,y)\Vert p(x)p(y))`$.
- Gaussian KL: $`D_{KL}(\mathcal{N}(\mu_1,\sigma_1^2)\Vert\mathcal{N}(\mu_2,\sigma_2^2))=\ln\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12`$.
- Bias–variance: $`\mathrm{MSE}=\text{bias}^2+\text{variance}+\sigma^2_{\text{noise}}`$.

## Handy numbers

| Quantity | Value |
|---|---|
| $`\sigma'(0)`$ | $`0.25`$ |
| He init std | $`\sqrt{2/n_{in}}`$ |
| Xavier init std | $`\sqrt{2/(n_{in}+n_{out})}`$ |
| Transformer layer parameters | $`\approx12d^2`$ (with $`d_{ff}=4d`$) |
| Training compute | $`\approx6ND`$ FLOPs |
| Adam memory (mixed precision) | $`\approx16`$ bytes per parameter |

## Self-check (answers in the linked modules)

1. What is the shape of $`\partial L/\partial W`$ if $`W\in\mathbb{R}^{m\times n}`$? ([02](/anuxlab/deep-learning-systems/wiki/Module-02))
2. Why is $`\hat{\mathbf{y}}=XW`$ with no nonlinearity no more expressive with depth? ([05](/anuxlab/deep-learning-systems/wiki/Module-05))
3. What does $`D_{KL}(p\Vert q)=0`$ imply? ([03](/anuxlab/deep-learning-systems/wiki/Module-03))
4. Which singular value controls the spectral norm of $`A`$? ([01](/anuxlab/deep-learning-systems/wiki/Module-01))
