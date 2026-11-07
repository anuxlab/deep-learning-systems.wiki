[[Module-22|← Back to Module 22]]

# Module 22 — Implementation Roadmap

## Implementation goals
- Fine-tune a small pretrained model where feasible.
- Compare frozen-feature and fine-tuned results.
- Record compute and parameter-efficiency.

## Recommended workflow
1. Start with a tiny deterministic input.
2. Write down expected shapes and intermediate values.
3. Implement the central operation in NumPy where useful.
4. Add unit tests for shapes, invariants and boundary cases.
5. Reproduce the method in PyTorch.
6. Verify selected gradients using finite differences or an independent derivation.
7. Train on a small benchmark or toy dataset.
8. Record runtime, memory, configuration and random seed.
9. Explain discrepancies and limitations.

## Required experiment record
- Python and package versions
- Hardware and accelerator
- Dataset and license
- Preprocessing and split strategy
- Model configuration and parameter count
- Optimizer, learning rate, batch size and epochs
- Random seed and checkpoint selection rule
- Metrics, runtime and memory
- Deviations, failed runs and limitations

## Implementation status
- [ ] Planned
- [ ] NumPy implementation
- [ ] PyTorch implementation
- [ ] Unit tests
- [ ] Gradient/numerical verification
- [ ] Experiment completed
- [ ] Independently validated
