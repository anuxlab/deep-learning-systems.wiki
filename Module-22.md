# Module 22: Transfer Learning, Domain Adaptation and Foundation Models

**Level:** Advanced  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Transfer learning reuses representations or parameters learned on one task or dataset. It can reduce data and compute requirements, but source and target distributions may differ. Fine-tuning strategy determines which parameters adapt and how much prior knowledge is retained.

### How the ideas develop

Compare feature extraction and full fine-tuning. Study freezing, learning-rate choices, domain shift and catastrophic forgetting. Evaluate transfer against a target-domain baseline and document data and model provenance.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Explain why pretrained representations can reduce label needs.
- Distinguish feature extraction, fine-tuning and domain adaptation.
- Explain catastrophic forgetting.

## Prerequisites and connections

Modules 10, 16 and 17 provide generalization, representation-learning and pretrained-feature foundations.

**Useful background**
- [[Module-10|Module 10: Regularization and Generalization]]
- [[Module-16|Module 16: Autoencoders and Representation Learning]]
- [[Module-17|Module 17: Self-Supervised Learning]]

**Where these ideas are used next**
- [[Module-23|Module 23: Large Language Models and Foundation Models]]
- [[Module-24|Module 24: Evaluation and Robustness]]

## Navigation
- [[Module-22-Lesson-Map|Lesson Map]]
- [[Module-22-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-22-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-22-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-22-Research-Extensions|Research Extensions]]
- [[Module-22-transfer-learning-domain-adaptation-foundation-models|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-22-Lesson-01|Pretraining and downstream adaptation]]
2. [[Module-22-Lesson-02|Feature extraction versus fine-tuning]]
3. [[Module-22-Lesson-03|Frozen layers and gradual unfreezing]]
4. [[Module-22-Lesson-04|Domain shift and source/target distributions]]
5. [[Module-22-Lesson-05|Catastrophic forgetting]]
6. [[Module-22-Lesson-06|Linear probing and few-shot evaluation]]
7. [[Module-22-Lesson-07|Foundation model concept and broad pretraining]]
8. [[Module-22-Lesson-08|Adapters, LoRA and QLoRA]]
9. [[Module-22-Lesson-09|Data, compute and evaluation considerations]]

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


## Technical chapter

### 1. Why this area matters

Transfer learning reuses knowledge learned from a source task or domain. Domain adaptation addresses distribution differences between source and target. Foundation models are pretrained on broad data and adapted to downstream tasks, often with parameter-efficient methods.

### 2. Core mathematical formulation

A simple distribution-shift view distinguishes
$$
P_s(X,Y)\ne P_t(X,Y).
$$

Empirical target risk is
$$
R_t(f)=\mathbb E_{(x,y)\sim P_t}[\ell(f(x),y)].
$$

A low-rank adaptation update can be parameterized as
$$
W'=W+\Delta W,\qquad \Delta W=BA,
$$
where the rank of BA is much smaller than the dimensions of W.

### 3. Worked reasoning example

Freeze a pretrained encoder and train a small classification head. Then unfreeze the final block and compare validation performance, training cost and overfitting. This isolates the benefit of transferred representations.

### 4. Conceptual flow

```mermaid
flowchart TD
  A[Pretrained source model] --> B[Choose target task]
  B --> C{Adaptation strategy}
  C --> D[Feature extraction]
  C --> E[Full fine-tuning]
  C --> F[PEFT: LoRA / adapters]
  D --> G[Validate on target data]
  E --> G
  F --> G
```

### 5. Implementation and verification

Record the exact checkpoint, tokenizer, preprocessing, frozen parameters, trainable parameter count and data split. Compare linear probing, partial fine-tuning and LoRA under the same evaluation protocol.

### 6. Common failure modes and misconceptions

Source and target domains may differ. Fine-tuning can cause catastrophic forgetting. Test data must not be used for model selection. A pretrained checkpoint's license and data provenance matter.

### 7. Advanced and research directions

Study domain generalization, continual learning, adapters, prompt tuning, LoRA/QLoRA, model merging and data-efficient adaptation.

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
