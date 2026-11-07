# Module 02: Calculus, Multivariable Calculus and Matrix Differentiation

**Level:** Foundation  
**Scope:** Essential Foundation  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of calculus, multivariable calculus and matrix differentiation through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Distinguish derivative, gradient, Jacobian and Hessian.
- Apply chain rule to a computational graph.
- Explain reverse-mode differentiation.

## Detailed topic and subtopic checklist
- [ ] Limits, continuity and differentiability
- [ ] Derivative rules and chain rule
- [ ] Partial, directional and total derivatives
- [ ] Gradients and level sets
- [ ] Jacobians and vector-valued functions
- [ ] Hessians, curvature and Taylor approximation
- [ ] Computational graphs and reverse-mode autodiff
- [ ] Vector-Jacobian and Jacobian-vector products
- [ ] Matrix differentiation and shape-aware derivatives
- [ ] Finite-difference gradient checks

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Derive gradients for a two-layer network.
- Build a tiny reverse-mode autodiff engine as an extension.
- Compare analytical, finite-difference and PyTorch gradients.

## Critical interpretation
Backpropagation is repeated chain-rule application over a computational graph.

## Advanced extensions
Hessian-vector products, curvature-aware optimization and implicit differentiation.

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
