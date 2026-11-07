[[Module-23|Module 23 home]] | [[Module-23-Lesson-03|← Previous lesson]] | [[Module-23-Lesson-05|Next lesson →]]

# Lesson 04: Encoder-only, decoder-only and encoder–decoder families

**Parent module:** Module 23 — Large Language Models and Multimodal Deep Learning  
**Scope:** Advanced Extension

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

[[Module-23|Module 23 home]] | [[Module-23-Lesson-03|← Previous lesson]] | [[Module-23-Lesson-05|Next lesson →]]


## Focused technical explanation

### Concept and role

**Encoder-only, decoder-only and encoder–decoder families** should be understood in relation to the central problem of Module 23: Large language models are sequence models trained to represent and generate text. Autoregressive models optimize next-token prediction; masked-language models reconstruct masked tokens. Modern LLM workflows include tokenization, pretraining, supervised fine-tuning, preference alignment, decoding, evaluation and deployment. Multimodal models extend token-like representations to images, audio, video or other modalities.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

Autoregressive factorization:
$$
p(x_1,\ldots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{<t}).
$$

Next-token negative log-likelihood:
$$
L(\theta)=-\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
$$

Perplexity:
$$
\operatorname{PPL}=\exp\left(
-\frac1T\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})
\right).
$$

### How to reason through the topic

A tokenizer maps text to token IDs. The embedding layer maps IDs to vectors. Transformer blocks contextualize them. A language-model head produces logits over the vocabulary; softmax converts logits to a next-token distribution. Decoding chooses or samples a token and appends it to the context.

### Practical verification

Build a tiny character-level language model before using a pretrained model. Inspect tokenization, context length, logits, teacher-forced loss and autoregressive generation. Record decoding settings such as temperature, top-k and top-p.

### Misconceptions to avoid

Parameter count alone does not define capability. Perplexity is tokenizer- and dataset-dependent. A plausible answer can be factually wrong. Prompting, fine-tuning and retrieval solve different problems. Multimodal inputs require alignment and modality-specific preprocessing.

### Exercises

1. Give a precise definition of **Encoder-only, decoder-only and encoder–decoder families** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 23 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
