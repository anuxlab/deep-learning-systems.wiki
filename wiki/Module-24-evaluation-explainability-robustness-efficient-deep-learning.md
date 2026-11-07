# Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning

**Level:** Cross-cutting  
**Scope:** Essential Foundation + Advanced Extension  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of evaluation, explainability, robustness and efficient deep learning through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Choose metrics for task and class balance.
- Explain why one score is insufficient.
- Distinguish robustness, calibration, explainability and efficiency.

## Detailed topic and subtopic checklist
- [ ] Splits, leakage prevention and dataset documentation
- [ ] Classification: accuracy, precision, recall, F1, ROC-AUC, PR-AUC
- [ ] Regression: MAE, MSE, RMSE and R-squared
- [ ] Confusion matrix, thresholds and imbalance
- [ ] Calibration and uncertainty
- [ ] Baselines, ablations and statistical variability
- [ ] Saliency, Grad-CAM, Integrated Gradients and SHAP
- [ ] Adversarial examples and adversarial training
- [ ] Distribution shift and OOD detection
- [ ] Parameters, FLOPs/MACs, latency, throughput and memory
- [ ] Mixed precision, accumulation and checkpointing
- [ ] Pruning, quantization, distillation and deployment

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Produce an evaluation report with baseline and error analysis.
- Visualize an attribution method.
- Benchmark latency and memory.

## Critical interpretation
Evaluate on intended deployment distributions with a transparent protocol.

## Advanced extensions
Fairness, privacy, monitoring and ML lifecycle governance.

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
