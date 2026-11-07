# Module 23: Large Language Models and Multimodal Deep Learning

**Curriculum part:** Specialized and Modern Deep Learning  
**Study level:** Advanced  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

LLMs are sequence models trained to predict tokens at scale. Their behaviour depends on tokenization, architecture, data, pretraining, post-training and decoding.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 03, 10, 14, 15, 17 and 22.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

Tokenizers map text to IDs; tokens are not necessarily words or characters. Decoder-only models commonly minimize next-token negative log-likelihood with shifted inputs/targets. Generation appends selected tokens autoregressively. Post-training includes instruction tuning and preference optimization. Decoding includes greedy, beam, temperature, top-k and nucleus sampling. Retrieval-augmented generation supplies external context but does not guarantee grounded answers. Multimodal models encode image, audio or video inputs and align representations with language. Evaluation must address factuality, robustness, safety, contamination and task quality.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
\mathcal{L}_{\mathrm{LM}}(\theta)=-\sum_t\log p_\theta(x_t|x_{<t})
$$

$L=−Σ_t log pθ(x_t\midx_<t)$. Temperature sampling `p=softmax(z/T)`. Lower T sharpens the distribution; higher T flattens it.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

Given logits (3,2,0), temperature 2 changes them to (1.5,1,0) before softmax, increasing probability on alternatives. Temperature changes diversity, not truthfulness.

Use the example as a check on notation and implementation. Change one input at a time and verify how the output changes; this is often more informative than immediately moving to a large dataset.

## 7. Computational workflow

```mermaid
flowchart TD
    A[Define the problem and data] --> B[Identify mathematical objects]
    B --> C[Write equations and tensor shapes]
    C --> D[Work through a small numerical case]
    D --> E[Implement the operation]
    E --> F[Verify outputs and gradients]
    F --> G[Evaluate limitations and connect to later modules]
```

## 8. Implementation and verification

Verify token/target shifting; measure held-out perplexity; compare decoding strategies. For RAG, evaluate retrieval recall separately from answer faithfulness. Record model, tokenizer, context length, prompt and decoding settings.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-23-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Perplexity is comparable only under compatible tokenization/protocols. Longer context does not guarantee retrieval. Sampling controls diversity, not factual correctness. Retrieval may return irrelevant or adversarial content.

## 10. Advanced directions

Study scaling laws, data curation, MoE, speculative decoding, KV cache, quantization, RAG, tool use, alignment and multimodal tokenization.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-23-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-23-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-23-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-23-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- Brown, T. B., et al. (2020). Language models are few-shot learners. NeurIPS.
- Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. NeurIPS.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. ICML.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-23-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
