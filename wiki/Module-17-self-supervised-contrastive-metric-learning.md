# Module 17: Self-Supervised, Contrastive and Metric Learning

**Level:** Advanced  
**Scope:** Advanced Extension  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of self-supervised, contrastive and metric learning through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Explain self-generated supervision.
- Derive a contrastive objective.
- Explain positives, negatives and temperature.

## Detailed topic and subtopic checklist
- [ ] Supervised, unsupervised and self-supervised distinctions
- [ ] Pretext tasks and proxy objectives
- [ ] Positive/negative pairs and similarity functions
- [ ] Embedding normalization and temperature
- [ ] Contrastive loss and InfoNCE
- [ ] Siamese/twin-tower networks
- [ ] Triplet loss, anchor/positive/negative and margin
- [ ] SimCLR and MoCo mechanisms
- [ ] Linear-probe and kNN-probe evaluation

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Build a Siamese network.
- Implement contrastive or triplet loss.
- Compare embedding quality.

## Critical interpretation
Results depend on pair construction, augmentations, batch composition and evaluation.

## Advanced extensions
BYOL, DINO, masked prediction and multimodal contrastive learning.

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
