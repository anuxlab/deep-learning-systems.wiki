# Module 06: Loss Functions, Gradient Descent and Empirical Risk Minimization

**Level:** Beginner–Intermediate  
**Scope:** Course Core + Essential Foundation  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of loss functions, gradient descent and empirical risk minimization through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Select a loss for a task and output distribution.
- Derive MSE and cross-entropy.
- Explain empirical risk minimization.

## Detailed topic and subtopic checklist
- [ ] Prediction, target, residual and objective
- [ ] 0–1 loss and differentiable surrogate losses
- [ ] MSE, MAE and Huber regression losses
- [ ] Binary and categorical cross-entropy
- [ ] Sigmoid, softmax and negative log-likelihood
- [ ] Empirical versus population risk
- [ ] Batch, stochastic and mini-batch gradient descent
- [ ] Learning rate and convergence
- [ ] Feature scaling and conditioning

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Implement losses from scratch.
- Perform gradient updates by hand and NumPy.
- Plot convergence under different learning rates.

## Critical interpretation
A loss encodes an objective and assumptions; scale and curvature affect training.

## Advanced extensions
Focal loss, class-weighted objectives and distributionally robust optimization.

## Suggested deliverables
- Concept summary and notation table.
- Mathematical derivation and worked numerical example.
- Architecture or computational-flow diagram.
- Focused notebook with incremental cells.
- Tests or numerical checks for the core operation.
- Short experiment report with limitations.
- References to authoritative sources.

## Completion checklist
- [ ] I can explain the motivation without code.
- [ ] I can define the symbols and tensor dimensions.
- [ ] I can derive or explain the central equations.
- [ ] I have solved a small numerical example.
- [ ] I have implemented the core mechanism where appropriate.
- [ ] I have checked outputs, gradients or invariants.
- [ ] I have interpreted experiments and limitations.
- [ ] I have separated course material from extensions.
