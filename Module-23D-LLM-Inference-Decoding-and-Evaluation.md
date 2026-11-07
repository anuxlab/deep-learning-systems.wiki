# LLM Inference, Decoding, Serving and Evaluation

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Autoregressive inference

At each generation step, the model computes a distribution over the next token. Decoding selects a token and appends it to the context until a stop condition is reached.

- Greedy decoding selects the highest-probability token.
- Temperature rescales logits.
- Top-k restricts sampling to the k most likely tokens.
- Top-p retains the smallest set whose cumulative probability reaches p.
- Beam search tracks multiple candidate sequences and is useful in some tasks, but can reduce diversity.

## 2. KV cache

For causal attention, previously computed keys and values can be cached so that they do not need to be recomputed at every generation step. Cache memory grows with layers, batch size, context length, number of KV heads and head dimension.

## 3. Evaluation dimensions

Measure task correctness, factuality, instruction following, calibration, robustness, latency, throughput, memory, refusal behaviour and safety. Human evaluation may be needed for open-ended quality, but it should use a documented rubric and blinded comparisons where possible.

## 4. Serving flow

```mermaid
sequenceDiagram
  participant U as User
  participant S as Serving layer
  participant M as Model
  U->>S: Prompt and generation settings
  S->>M: Token IDs and cache
  loop Each generated token
    M-->>S: Next-token logits
    S->>S: Decode and append token
  end
  S-->>U: Generated response
```

## 5. Practical measurements

Report time-to-first-token, inter-token latency, tokens per second, peak memory, context length, batch size and concurrency. Distinguish model inference time from tokenization, queueing and network overhead.

**Reading:** Hugging Face generation documentation, https://huggingface.co/docs/transformers/main_classes/text_generation; vLLM documentation, https://docs.vllm.ai/.

