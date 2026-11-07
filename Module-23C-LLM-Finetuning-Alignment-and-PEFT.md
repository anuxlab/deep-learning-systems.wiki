# LLM Fine-Tuning, Instruction Tuning, Alignment and PEFT

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Adaptation stages

- **Continued pretraining:** continue language modelling on domain text.
- **Supervised fine-tuning (SFT):** train on instruction/response examples.
- **Preference optimization:** use preference data to encourage desired responses.
- **Parameter-efficient fine-tuning (PEFT):** update a small number of parameters while keeping most base weights frozen.

## 2. LoRA

LoRA represents a weight update as a low-rank product:
$$
W'=W+\frac{\alpha}{r}BA,
$$
where $A\in\mathbb R^{r\times d_{in}}$, $B\in\mathbb R^{d_{out}\times r}$ and rank r is much smaller than the original dimensions. The base matrix W can remain frozen.

## 3. Preference objectives

A common preference-based objective compares a preferred response y_w with a rejected response y_l relative to a reference policy. Exact formulations differ; document the algorithm and its assumptions rather than treating all alignment methods as identical.

## 4. Adaptation flow

```mermaid
flowchart TD
  A[Base checkpoint] --> B[Prepare instruction dataset]
  B --> C[Supervised fine-tuning]
  C --> D[Validation and safety evaluation]
  D --> E{Need preference alignment?}
  E -->|Yes| F[Preference data and optimization]
  E -->|No| G[Package adapter / checkpoint]
  F --> G
  G --> H[Regression and deployment tests]
```

## 5. Reproducibility

Record base model revision, tokenizer, chat template, data provenance, sequence length, trainable parameter count, optimizer, learning rate, quantization configuration and evaluation set. Keep test prompts separate from training and tuning.

**Reading:** Hu et al. (2021/2022), LoRA, https://arxiv.org/abs/2106.09685; Dettmers et al. (2023), QLoRA, https://arxiv.org/abs/2305.14314; Rafailov et al. (2023), DPO, https://arxiv.org/abs/2305.18290.

