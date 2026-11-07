[[Module-10|Module 10 home]] | [[Module-10-Lesson-09|← Previous lesson]]

# Lesson 10: ERM, model capacity, VC dimension (conceptual), overparameterization and double descent

**Parent module:** Module 10 — Regularization, Generalization and Learning Theory  
**Scope:** Course Core + Essential Foundation

## Learning purpose
Understand this concept as part of the larger module. Begin with its motivation and prerequisite ideas before moving to equations or implementation.

## What to learn
- Precise definition and terminology.
- Motivation: what problem does this concept address?
- Assumptions and where the concept applies.
- Mathematical formulation, with every symbol defined.
- Tensor shapes and computational interpretation, where relevant.
- A small worked example.
- Common misconceptions and failure cases.
- Connections to earlier and later lessons.

## Mathematical treatment
Document the relevant equations and derive them step by step. Include at least one numerical example that can be checked manually. If the concept is not primarily mathematical, explain its algorithmic or architectural mechanism instead.

## Implementation and verification
Where applicable:
- Build a minimal NumPy implementation.
- Reproduce the operation in PyTorch.
- Test shapes, boundary cases and numerical stability.
- Compare outputs or gradients against an independent calculation.

## Check your understanding
1. State the concept in your own words.
2. What assumptions does it make?
3. How does it connect to the other lessons in this module?
4. What would fail if one of its assumptions were violated?

## Further study
Consult the module references and the original/authoritative source for this topic. Add citations when this lesson is expanded into a full textbook page.


---

[[Module-10|Module 10 home]] | [[Module-10-Lesson-09|← Previous lesson]]


## Focused technical explanation

### Concept and role

**ERM, model capacity, VC dimension (conceptual), overparameterization and double descent** should be understood in relation to the central problem of Module 10: Generalization is the ability to perform well on unseen data. Regularization changes the training procedure or objective to discourage brittle solutions. Evaluation must separate training, validation and test information to avoid optimistic estimates.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

A regularized objective is
$$
L_{\mathrm{total}}(\theta)=L_{\mathrm{data}}(\theta)+\lambda\Omega(\theta).
$$

L2 penalty:
$$
\Omega(\theta)=\frac12\|\theta\|_2^2.
$$

A generalization gap is
$$
\mathrm{Gap}=R_{\mathrm{test}}-R_{\mathrm{train}}.
$$

### How to reason through the topic

Increasing lambda in an L2-regularized linear model shrinks coefficients. This can reduce variance but too much regularization increases bias. Choose lambda using validation data, not the test set.

### Practical verification

Compare training and validation curves with and without dropout, weight decay, augmentation and early stopping. Fix the data split and random seeds; report mean and standard deviation across repeated runs.

### Misconceptions to avoid

Weight decay and L2 penalty are equivalent only under particular optimizer/update conditions; AdamW decouples decay from adaptive gradient scaling. Data leakage can invalidate test results. Dropout is typically disabled at inference.

### Exercises

1. Give a precise definition of **ERM, model capacity, VC dimension (conceptual), overparameterization and double descent** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 10 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
