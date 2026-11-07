# Mathematical Foundations

## 1. Linear algebra
- Scalars, vectors, matrices and higher-order tensors; dimensions, shapes and broadcasting.
- Vector addition, scalar multiplication, dot products, inner products and matrix multiplication.
- L1, L2 and Frobenius norms; distances, orthogonality and projections.
- Linear independence, span, basis, rank, null space and column space.
- Linear transformations, composition and change of basis.
- Eigenvalues, eigenvectors, diagonalization and spectral intuition.
- Singular Value Decomposition (SVD), low-rank approximation.
- Positive-definite and positive-semidefinite matrices.
- Tensor contractions and common neural-network layouts.

**Connection:** weights are learned transformations; embeddings are learned vectors; norms appear in regularization; rank and SVD explain low-rank structure.

## 2. Calculus and matrix calculus
- Limits, continuity, derivatives and differentiability.
- Product, quotient and chain rules.
- Partial and directional derivatives; gradients and level sets.
- Jacobians for vector-valued functions; Hessians and curvature.
- Taylor approximation and computational graphs.
- Reverse-mode automatic differentiation; vector-Jacobian and Jacobian-vector products.
- Shape-aware matrix differentiation and finite-difference gradient checks.

Gradient descent:
\\[
\\theta_{t+1}=\\theta_t-\\eta\\nabla_\\theta L(\\theta_t).
\\]

Central-difference check:
\\[
\\frac{\\partial L}{\\partial\\theta_i}\\approx
\\frac{L(\\theta+\\epsilon e_i)-L(\\theta-\\epsilon e_i)}{2\\epsilon}.
\\]

## 3. Probability and statistics
- Events, conditional probability and Bayes' theorem.
- Discrete/continuous random variables; PMF, PDF and CDF.
- Expectation, variance, covariance, independence.
- Joint, marginal and conditional distributions.
- Bernoulli, categorical, binomial, Gaussian and uniform distributions.
- Sampling, Monte Carlo estimation and maximum likelihood.
- Bias, variance and statistical estimation.

## 4. Information theory
- Self-information, entropy, cross-entropy and KL divergence.
- Mutual information and conditional entropy.
- Jensen's inequality and its role in variational derivations.

\\[
H(p)=-\\sum_xp(x)\\log p(x),\\qquad
H(p,q)=-\\sum_xp(x)\\log q(x)
\\]
\\[
D_{KL}(p\\Vert q)=\\sum_xp(x)\\log\\frac{p(x)}{q(x)}.
\\]

KL divergence is non-negative but generally asymmetric.

## 5. Numerical computation
- Floating-point representation, rounding, cancellation, overflow and underflow.
- Stable softmax and log-sum-exp.
- Stable logarithms, gradient scaling and accumulation.
- Mixed precision and loss scaling.
- Reproducibility limitations across hardware and libraries.

## Mastery checklist
- [ ] Track every tensor shape in a model.
- [ ] Distinguish derivative, gradient, Jacobian and Hessian.
- [ ] Derive gradients for elementary computational graphs.
- [ ] Compute expectation and variance for simple distributions.
- [ ] Derive binary and categorical cross-entropy.
- [ ] Explain why KL divergence is asymmetric.
- [ ] Explain numerical instability in softmax and logarithms.
- [ ] Verify an analytical gradient numerically.


## Focused topic navigation

[[Foundations-Submodule-Index|Open the focused submodule index]]. The foundational sequence is also divided into named pages for tensor mathematics, linear algebra, calculus, probability, information theory, neuron models, perceptrons, activations and expressivity.
