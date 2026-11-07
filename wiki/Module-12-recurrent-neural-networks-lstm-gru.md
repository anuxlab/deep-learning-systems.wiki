# Module 12: Recurrent Neural Networks, LSTM and GRU

**Level:** Intermediate  
**Scope:** Course Core  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of recurrent neural networks, lstm and gru through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Unroll an RNN and derive recurrent gradients.
- Explain long-range dependency difficulties.
- Compare LSTM and GRU gates.

## Detailed topic and subtopic checklist
- [ ] Sequential data, temporal dependence and variable length
- [ ] Parameter sharing across time
- [ ] Vanilla RNN equations and unrolled graph
- [ ] Many-to-one, one-to-many and many-to-many
- [ ] Character-level language modelling
- [ ] Sequence loss and teacher forcing (extension)
- [ ] BPTT and truncated BPTT
- [ ] Vanishing/exploding gradients and clipping
- [ ] Bidirectional and stacked RNNs
- [ ] LSTM cell/hidden state and forget/input/output gates
- [ ] GRU update/reset gates and LSTM comparison

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Implement vanilla RNN and BPTT.
- Implement LSTM/GRU cell steps.
- Train a small sequence classifier.

## Critical interpretation
Truncated BPTT limits the gradient horizon; it does not mathematically eliminate vanishing gradients.

## Advanced extensions
State-space models and modern recurrent alternatives.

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
