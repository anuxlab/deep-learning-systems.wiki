# Module 15: Positional Encoding and Modern Attention Variants

**Level:** Advanced  
**Scope:** Course Core + Advanced Extension  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of positional encoding and modern attention variants through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Explain why position is needed.
- Derive sinusoidal encoding.
- Compare absolute and relative positions.

## Detailed topic and subtopic checklist
- [ ] Why content-only self-attention lacks sequence order
- [ ] Constant and one-hot positional representations
- [ ] Learned positional embeddings
- [ ] Sinusoidal encoding and frequency interpretation
- [ ] Relative positions: Transformer-XL and Shaw
- [ ] T5 relative position bias
- [ ] DeBERTa disentangled attention
- [ ] RoPE
- [ ] ALiBi
- [ ] Context length and position extrapolation

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Plot sinusoidal encodings.
- Implement learned, sinusoidal and RoPE variants.
- Visualize relative biases.

## Critical interpretation
Verify implementation details against original papers; named methods evolve.

## Advanced extensions
Long-context scaling and position extrapolation research.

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
