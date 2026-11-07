[[Module-09|Module 09 home]] | [[Module-09-Lesson-04|← Previous lesson]] | [[Module-09-Lesson-06|Next lesson →]]

# Lesson 05: BatchNorm: batch statistics, running statistics, gamma and beta

**Parent module:** Module 09 — Weight Initialization, Normalization and Gradient Flow  
**Scope:** Essential Foundation + Course Core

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

[[Module-09|Module 09 home]] | [[Module-09-Lesson-04|← Previous lesson]] | [[Module-09-Lesson-06|Next lesson →]]


## Focused technical explanation

### Concept and role

**BatchNorm: batch statistics, running statistics, gamma and beta** should be understood in relation to the central problem of Module 09: Initialization and normalization influence signal and gradient propagation through depth. Poorly scaled weights can cause activations or gradients to vanish or explode. BatchNorm and LayerNorm normalize different axes and have different behaviour during training and inference.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

For a layer with fan-in $n$ and fan-out $m$, common scales include
$$
\operatorname{Var}(W_{ij})=\frac{2}{n}
\quad\text{(He initialization for ReLU)}
$$
and
$$
\operatorname{Var}(W_{ij})=\frac{2}{n+m}
\quad\text{(Glorot/Xavier normal)}.
$$

Layer normalization for one feature vector:
$$
\operatorname{LN}(x)=\gamma\odot
\frac{x-\mu(x)}{\sqrt{\sigma^2(x)+\epsilon}}+\beta.
$$

### How to reason through the topic

If each layer multiplies activation variance by roughly 2, after L layers variance scales like $2^L$. Initialization aims to keep the scale approximately stable rather than allowing exponential growth or decay.

### Practical verification

Record activation means, variances and gradient norms layer by layer during the first few batches. Compare Xavier and He initialization under sigmoid and ReLU activations.

### Misconceptions to avoid

BatchNorm uses batch statistics during training and running estimates at evaluation. LayerNorm normalizes features per example and is common in Transformers. Initialization rules depend on activation and architecture.

### Exercises

1. Give a precise definition of **BatchNorm: batch statistics, running statistics, gamma and beta** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 09 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
