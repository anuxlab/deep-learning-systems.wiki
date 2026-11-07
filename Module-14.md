# Module 14: Transformer Architecture and Attention Mechanisms

**Level:** Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Transformers replace recurrent sequence processing with attention and position-wise feedforward transformations. Self-attention computes interactions among tokens in parallel, while multi-head attention learns several representation subspaces. Residual connections and normalization support deep stacks.

### How the ideas develop

Start with token embeddings and query, key and value projections. Derive scaled dot-product attention, masking and multi-head concatenation. Trace tensor shapes through an encoder block and decoder block, including residual and feedforward paths.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Derive scaled dot-product attention.
- Track dimensions across heads.
- Explain masks, residuals and feed-forward layers.

## Prerequisites and connections

Modules 01–03, 05–09 provide the linear algebra, calculus, probability, nonlinearities and optimization background.

**Useful background**
- [[Module-01|Module 01: Linear Algebra and Tensor Mathematics]]
- [[Module-02|Module 02: Calculus and Matrix Differentiation]]
- [[Module-03|Module 03: Probability and Information Theory]]
- [[Module-13|Module 13: Attention Mechanisms]]

**Where these ideas are used next**
- [[Module-15|Module 15: Positional Encoding and Modern Attention]]
- [[Module-22|Module 22: Foundation Models]]
- [[Module-23|Module 23: Large Language Models]]

## Navigation
- [[Module-14-Lesson-Map|Lesson Map]]
- [[Module-14-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-14-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-14-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-14-Research-Extensions|Research Extensions]]
- [[Module-14-transformer-architecture-attention-mechanisms|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-14-Lesson-01|Tokenization overview and embeddings]]
2. [[Module-14-Lesson-02|Queries, keys and values]]
3. [[Module-14-Lesson-03|Scaled dot-product self-attention]]
4. [[Module-14-Lesson-04|Attention scores and softmax]]
5. [[Module-14-Lesson-05|Permutation equivariance without positional information]]
6. [[Module-14-Lesson-06|Causal and padding masks]]
7. [[Module-14-Lesson-07|Multi-head attention: split, parallel heads, concatenate, output projection]]
8. [[Module-14-Lesson-08|Position-wise feed-forward network]]
9. [[Module-14-Lesson-09|Residual connections and normalization]]
10. [[Module-14-Lesson-10|Encoder/decoder blocks and cross-attention]]
11. [[Module-14-Lesson-11|Autoregressive versus bidirectional patterns]]

## How to complete this module
1. Study the lessons in prerequisite order.
2. Write a notation sheet and derive central equations.
3. Solve at least one hand-worked example per major mechanism.
4. Implement core operations where appropriate.
5. Verify outputs and gradients.
6. Complete conceptual and coding exercises.
7. Record limitations and research extensions.

## Completion status
- [ ] Conceptual understanding
- [ ] Mathematical derivations
- [ ] Worked numerical examples
- [ ] NumPy implementation (where applicable)
- [ ] PyTorch implementation (where applicable)
- [ ] Tests and numerical verification
- [ ] Experiments and interpretation
- [ ] Revision and self-assessment


## Focused architecture reference

- [[Module-14A-Transformer-Block-and-Attention|14A — Transformer Blocks: Attention, Feedforward Layers and Residual Paths]]

## Technical chapter

### 1. Why this area matters

The Transformer replaces recurrent sequence transitions with attention and position-wise feedforward layers. Multi-head self-attention lets each token aggregate information from other tokens. Residual connections, normalization and positional information make the stack trainable and order-aware.

### 2. Core mathematical formulation

Scaled dot-product attention:
$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

For one head, $Q=XW_Q$, $K=XW_K$, $V=XW_V$. Multi-head attention concatenates head outputs and applies $W_O$.

### 3. Worked reasoning example

With token representations X of shape (B,T,d_model), projections produce Q,K,V of shape (B,h,T,d_k), where $d_k=d_{model}/h$. The attention matrix per head has shape (B,h,T,T). A causal mask prevents position t from attending to future positions.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Token embeddings + positions] --> B[Multi-head self-attention]
  B --> C[Residual + normalization]
  C --> D[Position-wise feedforward network]
  D --> E[Residual + normalization]
  E --> F[Next Transformer block]
```

### 5. Implementation and verification

Build a single attention head with explicit tensor shapes before using `nn.MultiheadAttention`. Test causal masking, padding masks, attention dimensions and residual shape compatibility.

### 6. Common failure modes and misconceptions

Self-attention is permutation equivariant without positional information. The standard attention matrix costs O(T^2) memory and compute in sequence length. Encoder self-attention, decoder causal self-attention and cross-attention are distinct.

### 7. Advanced and research directions

Study pre-LN versus post-LN, rotary embeddings, grouped-query attention, multi-query attention, FlashAttention, sparse attention and mixture-of-experts layers.

### 8. Suggested practical assignment

1. Reproduce the smallest mathematical example by hand.
2. Implement the central operation using NumPy.
3. Implement the same operation using PyTorch.
4. Compare outputs and gradients with numerical tolerances.
5. Change one assumption or hyperparameter and document what changes.
6. Record environment, random seed, data split, compute budget and limitations.

### 9. Completion criteria

- [ ] Explain the motivation and assumptions without notes.
- [ ] Derive the principal equations and define every symbol.
- [ ] Complete at least one worked numerical example.
- [ ] Trace tensor shapes through the computation.
- [ ] Implement and test the central mechanism.
- [ ] Explain at least two failure modes.
- [ ] Read one primary paper and summarize its contribution and limitations.


> **Content status:** This page now contains a technical chapter and a practical learning specification. The linked lesson pages provide focused subtopic treatment; experiments are not claimed complete until their result logs are added.
