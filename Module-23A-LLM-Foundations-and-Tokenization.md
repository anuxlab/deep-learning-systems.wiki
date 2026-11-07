# LLM Foundations: Tokens, Embeddings and Language Modelling

**Parent curriculum:** Deep Learning Wiki  
**Status:** Expanded technical reference

## 1. Language modelling

A language model assigns probabilities to token sequences. An autoregressive model factorizes:
$$
p(x_{1:T})=\prod_{t=1}^{T}p(x_t\mid x_{<t}).
$$
Training minimizes next-token negative log-likelihood:
$$
\mathcal L(\theta)=-\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
$$

A masked language model instead predicts selected masked tokens using surrounding context. These objectives create different attention and generation behaviours.

## 2. Tokenization

A tokenizer converts text into token IDs. Common approaches include byte-level BPE, WordPiece and SentencePiece variants. Tokenization affects vocabulary size, sequence length, multilingual coverage and the meaning of perplexity.

A text string is not necessarily one token per word. Punctuation, whitespace, Unicode and rare words may be split into multiple pieces.

## 3. Embeddings and logits

For vocabulary size V and hidden dimension d, an embedding table is $E\in\mathbb R^{V\times d}$. Token IDs index rows of E. The final hidden state is mapped to vocabulary logits:
$$
z_t=W_{lm}h_t+b,\qquad p_t=\operatorname{softmax}(z_t).
$$

## 4. End-to-end flow

```mermaid
flowchart TD
  A[Raw text] --> B[Tokenizer]
  B --> C[Token IDs]
  C --> D[Token embeddings]
  D --> E[Transformer context]
  E --> F[Vocabulary logits]
  F --> G[Next-token distribution]
```

## 5. Practical inspection

Use a tokenizer tool to inspect token IDs, decoded tokens, special tokens, truncation and padding. Record tokenizer version with the model checkpoint. Compare token counts for different languages and text domains.

**Reading:** Jurafsky & Martin, *Speech and Language Processing* (online draft), https://web.stanford.edu/~jurafsky/slp3/; Vaswani et al. (2017), https://arxiv.org/abs/1706.03762.

