# Diffusion Processes: Forward Noising and Reverse Denoising

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Forward process

The forward Markov chain gradually adds Gaussian noise:
$$
q(x_t\mid x_{t-1})=\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I),
\qquad \alpha_t=1-\beta_t.
$$
With $\bar\alpha_t=\prod_{s=1}^t\alpha_s$, the closed-form marginal is
$$
q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).
$$

## 2. Reverse process

A learned model approximates reverse transitions:
$$
p_\theta(x_{t-1}\mid x_t)=
\mathcal N(\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)).
$$
In common DDPM parameterizations the network predicts noise and the mean is derived from that prediction.

## 3. Training and generation are different

Training samples a real x0, timestep t and noise epsilon, then predicts the known epsilon. Generation starts from random noise and repeatedly applies the learned reverse transition.

```mermaid
flowchart LR
  A[Real x0] --> B[x1]
  B --> C[x2]
  C --> D[...]
  D --> E[xT: noise]
  E -. learned reverse .-> F[xT-1]
  F -. learned reverse .-> G[...]
  G -. learned reverse .-> H[Generated x0]
```

**Primary reading:** Ho, Jain & Abbeel (2020), https://arxiv.org/abs/2006.11239.

