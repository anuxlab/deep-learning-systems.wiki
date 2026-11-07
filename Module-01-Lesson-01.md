# Lesson 01: Scalars, vectors, matrices and tensors; dimensions, shapes, indexing and broadcasting

**Parent module:** [[Module-01|Module 01 home]]  
**Reading sequence:** [[Module-01-Lesson-02|Next lesson]]

## 1. Learning purpose

This lesson focuses on **Scalars, vectors, matrices and tensors; dimensions, shapes, indexing and broadcasting**. Begin with the object being modelled, the assumptions under which the method is valid, and the exact input/output shapes. Then connect the local idea to the parent module rather than treating the equation as an isolated formula.

By the end of the lesson, you should be able to:

- Define the concept precisely and identify its assumptions.
- Explain the mathematical operation and the role of each symbol.
- Work through a small example and check dimensions or probability constraints.
- Implement a minimal version and compare it with a trusted library operation.
- Identify at least one limitation and a relevant extension.

## 2. Conceptual explanation

The topic belongs to Module 01, so interpret it in the context of that module's central problem. Distinguish the mathematical object from its implementation: a tensor is data with named axes; a model is a composition of operations; an objective defines what is optimized; and an optimizer specifies how parameters are updated. For architecture topics, trace the information path from inputs to outputs. For learning topics, separate the forward computation, loss calculation, gradient computation and parameter update. For probabilistic topics, state the sample space and conditioning assumptions.

## 3. Mathematical connection

For a batch matrix $X\in\mathbb{R}^{B\times d_{in}}$ and weights $W\in\mathbb{R}^{d_{in}\times d_{out}}$, a dense transformation is $Y=XW+b$. The inner dimensions must agree.

The expression is a module-level anchor. Apply only the parts relevant to this lesson. Define dimensions and conventions before manipulating it; do not infer tensor shape from a variable name. If a quantity is averaged, identify the reduction axis and denominator.

## 4. Worked reasoning

Construct the smallest non-trivial case that exposes the mechanism. Write each intermediate quantity, preserve its shape, and perform the arithmetic in a fixed order. Check invariants such as normalized probabilities, compatible matrix dimensions, non-negative variances, or a valid graph degree. Compare the hand calculation with a short numerical implementation. If the result differs, inspect conventions (batch-first versus sequence-first, logits versus probabilities, sum versus mean, padding and masking) before changing the mathematics.

## 5. Implementation and verification

Check a small matrix product by hand, then compare NumPy `X @ W` with the framework layer after accounting for weight-layout conventions.

A reliable verification sequence is:

1. Create a tiny deterministic input with known dimensions.
2. Compute the result manually or with a short NumPy reference.
3. Run the corresponding PyTorch operation.
4. Compare values with a numerical tolerance appropriate to the dtype.
5. Test a boundary case and an invalid-shape or invalid-parameter case.
6. Record the library version and all relevant conventions.

## 6. Common failure modes

- Using an equation without checking its assumptions or dimensions.
- Confusing a mathematical definition with one library's storage convention.
- Reporting a result without its reduction, normalization or masking convention.
- Validating only on a large dataset, where small implementation errors are difficult to isolate.
- Treating a training metric as evidence of generalization without held-out evaluation.

## 7. Exercises

1. Define **Scalars, vectors, matrices and tensors; dimensions, shapes, indexing and broadcasting** in your own words and identify its inputs and outputs.
2. State the assumptions and derive or explain the relevant equation.
3. Work a small numerical example by hand.
4. Implement the operation and verify it independently.
5. Give one failure case and explain how you would detect it.

## 8. Further reading and provenance

Use the parent module's selected references and the course source-coverage map. Distinguish material directly covered by the course PDFs from prerequisite mathematics and advanced extensions. Do not describe an extension as a lecture topic unless the source explicitly supports that attribution.

---

[[Module-01|Module 01 home]]
