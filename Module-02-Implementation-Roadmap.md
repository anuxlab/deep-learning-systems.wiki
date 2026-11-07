[[Module-02|← Back to Module 02]]

# Module 02 — Implementation Roadmap

## Implementation goals
- Derive gradients for a two-layer network.
- Build a tiny reverse-mode autodiff engine as an extension.
- Compare analytical, finite-difference and PyTorch gradients.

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

## Initial implementation sequence

1. **Build a minimal reference example.** Use a tiny synthetic input whose expected output can be calculated by hand.
2. **Implement the core operation.** Prefer a transparent NumPy version before using a high-level framework.
3. **Add shape and value checks.** Assert dimensions, data types, valid ranges and edge-case behaviour.
4. **Reproduce with PyTorch.** Compare outputs with numerical tolerances and inspect gradients when training is involved.
5. **Run a controlled experiment.** Change one design choice at a time and record configuration, random seed, runtime and results.
6. **Document limitations.** State what the implementation does not cover and what would be needed for a production-quality version.

For this module, the implementation should make the following ideas observable: Study limits and single-variable derivatives before partial derivatives and vector-valued functions. Learn gradient and Jacobian shapes, then Hessian curvature and computational graphs. Verify derivatives numerically with finite differences.
