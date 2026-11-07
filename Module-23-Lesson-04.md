[[Module-23|Module 23 home]] | [[Module-23-Lesson-03|← Previous lesson]] | [[Module-23-Lesson-05|Next lesson →]]

# Lesson 04: Encoder-only, decoder-only and encoder–decoder families

**Parent module:** Module 23 — Large Language Models and Multimodal Deep Learning  

## Introduction: Encoder-only, decoder-only and encoder–decoder families

This lesson examines **Encoder-only, decoder-only and encoder–decoder families** as a building block of large language models and multimodal deep learning. The central question is what problem this idea solves, what information it operates on, and how its mathematical or computational mechanism produces the desired result. In a deep-learning workflow, the topic should be understood at three levels: the conceptual purpose, the formal representation, and the behaviour observed in an implementation.

Start by identifying the inputs, outputs, assumptions and dimensions involved. Work through a small example by hand before relying on a library implementation. When the topic involves learning, distinguish the model's forward computation from the objective and the parameter update; when it involves an architecture, trace the information flow and tensor shapes. Finally, consider when the method may fail and which later topics build on it.

## Learning purpose
Begin with the motivation and prerequisites introduced in the lesson-specific introduction. Identify the inputs, outputs and assumptions before studying the formal details.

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
Use the equations and mechanism described in the technical explanation below as a starting point. Define every symbol, check dimensions, and work through a small example that can be verified independently.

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
Use the module reference list to identify a textbook treatment or original paper. Record which claims are supported by the source and which observations come from your own implementation.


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
