[[Module-06|Module 06 home]] | [[Module-06-Lesson-06|← Previous lesson]] | [[Module-06-Lesson-08|Next lesson →]]

# Lesson 07: Batch, stochastic and mini-batch gradient descent

**Parent module:** Module 06 — Loss Functions, Gradient Descent and Empirical Risk Minimization  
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

[[Module-06|Module 06 home]] | [[Module-06-Lesson-06|← Previous lesson]] | [[Module-06-Lesson-08|Next lesson →]]


## Focused technical explanation

### Concept and role

**Batch, stochastic and mini-batch gradient descent** should be understood in relation to the central problem of Module 06: Learning is framed as empirical risk minimization: choose parameters that minimize average loss on observed examples. Loss functions encode the task and the optimization objective; gradient descent supplies an iterative method for reducing that objective.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

Empirical risk:
$$
\hat R(\theta)=\frac1N\sum_{i=1}^{N}\ell(f_\theta(x_i),y_i).
$$

Gradient descent:
$$
\theta_{t+1}=\theta_t-\eta\nabla_\theta\hat R(\theta_t).
$$

Binary cross-entropy for a logit z and label y:
$$
\ell(z,y)=-y\log\sigma(z)-(1-y)\log(1-\sigma(z)).
$$

### How to reason through the topic

For squared error $L(w)=\frac12(w-2)^2$, at w=0 the gradient is -2. With learning rate 0.1, one update gives w=0.2. The objective falls from 2 to 1.62, illustrating a local descent step.

### Practical verification

Compare MSE, MAE, binary cross-entropy and categorical cross-entropy on small hand-computable examples. Plot loss against a scalar parameter and verify the gradient numerically.

### Misconceptions to avoid

The loss function is not the same as the evaluation metric. Learning rate controls step size, not model capacity. A lower training loss does not guarantee better generalization. Class imbalance may require weighting, resampling or a task-specific objective.

### Exercises

1. Give a precise definition of **Batch, stochastic and mini-batch gradient descent** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 06 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
