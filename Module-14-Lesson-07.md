[[Module-14|Module 14 home]] | [[Module-14-Lesson-06|← Previous lesson]] | [[Module-14-Lesson-08|Next lesson →]]

# Lesson 07: Multi-head attention: split, parallel heads, concatenate, output projection

**Parent module:** Module 14 — Transformer Architecture and Attention Mechanisms  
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

[[Module-14|Module 14 home]] | [[Module-14-Lesson-06|← Previous lesson]] | [[Module-14-Lesson-08|Next lesson →]]


## Focused technical explanation

### Concept and role

**Multi-head attention: split, parallel heads, concatenate, output projection** should be understood in relation to the central problem of Module 14: The Transformer replaces recurrent sequence transitions with attention and position-wise feedforward layers. Multi-head self-attention lets each token aggregate information from other tokens. Residual connections, normalization and positional information make the stack trainable and order-aware.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

Scaled dot-product attention:
$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

For one head, $Q=XW_Q$, $K=XW_K$, $V=XW_V$. Multi-head attention concatenates head outputs and applies $W_O$.

### How to reason through the topic

With token representations X of shape (B,T,d_model), projections produce Q,K,V of shape (B,h,T,d_k), where $d_k=d_{model}/h$. The attention matrix per head has shape (B,h,T,T). A causal mask prevents position t from attending to future positions.

### Practical verification

Build a single attention head with explicit tensor shapes before using `nn.MultiheadAttention`. Test causal masking, padding masks, attention dimensions and residual shape compatibility.

### Misconceptions to avoid

Self-attention is permutation equivariant without positional information. The standard attention matrix costs O(T^2) memory and compute in sequence length. Encoder self-attention, decoder causal self-attention and cross-attention are distinct.

### Exercises

1. Give a precise definition of **Multi-head attention: split, parallel heads, concatenate, output projection** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 14 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
