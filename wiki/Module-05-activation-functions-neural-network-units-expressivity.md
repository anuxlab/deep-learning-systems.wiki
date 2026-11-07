# Module 05: Activation Functions, Neural Network Units and Expressivity

**Level:** Beginner–Intermediate  
**Scope:** Course Core + Essential Foundation  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of activation functions, neural network units and expressivity through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Explain why stacked linear layers remain linear.
- Compare activation ranges and derivatives.
- State what universal approximation does and does not guarantee.

## Detailed topic and subtopic checklist
- [ ] Linear, step and sigmoid units
- [ ] Tanh, ReLU, Leaky ReLU, PReLU, ELU, GELU, SiLU/Swish and Mish
- [ ] Softmax and probabilistic outputs
- [ ] Pre-activation and post-activation
- [ ] Derivatives and saturation
- [ ] Composition of nonlinear functions
- [ ] Decision regions from hidden layers
- [ ] Universal approximation theorem: statement, intuition and limitations
- [ ] Depth versus width and representation capacity

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Plot activations and derivatives.
- Visualize decision boundaries.
- Compare gradient flow across activations.

## Critical interpretation
Nonlinear activations enable nonlinear function classes; universal approximation does not guarantee easy optimization or generalization.

## Advanced extensions
Expressivity bounds, neural tangent kernel intuition and piecewise-linear regions.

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
