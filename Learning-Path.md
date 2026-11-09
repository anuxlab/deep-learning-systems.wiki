# Learning Paths

Pick the path that matches your background and goal. Each module lists its own prerequisites; each path ends with a **checkpoint** you can use to test yourself.

## How to study a chapter

1. Read *Overview* and *Beginner* first; look at the diagram before the maths.
2. Work through *Core concepts* with pen and paper — re-derive every boxed result without looking.
3. Reproduce the *Worked example* by hand, then run the *Implementation* code.
4. Attempt every *Conceptual question* **before** opening the answer.
5. Skim *Advanced topics*, and open at least one cited source.

## Path A — Complete beginner (14 weeks)

Assumes school algebra and basic Python. About 8–10 hours per week.

| Weeks | Modules | Focus | Checkpoint |
|---|---|---|---|
| 1–2 | [01](/anuxlab/deep-learning-systems/wiki/Module-01) , [02](/anuxlab/deep-learning-systems/wiki/Module-02) | tensors, SVD, gradients, autodiff | derive $`\partial L/\partial W=X^\top G`$ and verify with finite differences |
| 3 | [03](/anuxlab/deep-learning-systems/wiki/Module-03) | probability, MLE, cross-entropy | derive softmax cross-entropy gradient $`\mathbf{p}-\mathbf{y}`$ |
| 4 | [04](/anuxlab/deep-learning-systems/wiki/Module-04) → [05](/anuxlab/deep-learning-systems/wiki/Module-05) | perceptron, activations, universal approximation | solve XOR by hand with ReLU units |
| 5 | [06](/anuxlab/deep-learning-systems/wiki/Module-06) | losses, gradient descent | explain why $`\eta<2/L`$ |
| 6 | [07](/anuxlab/deep-learning-systems/wiki/Module-07) | MLP and backprop | implement and gradient-check a 2-layer MLP in NumPy |
| 7 | [08](/anuxlab/deep-learning-systems/wiki/Module-08) | optimizers and schedules | implement Adam from scratch |
| 8 | [09](/anuxlab/deep-learning-systems/wiki/Module-09) → [10](/anuxlab/deep-learning-systems/wiki/Module-10) | initialization, normalization, regularization | derive He init; diagnose over/underfitting |
| 9 | [11](/anuxlab/deep-learning-systems/wiki/Module-11) | CNNs | compute output sizes and receptive fields |
| 10 | [12](/anuxlab/deep-learning-systems/wiki/Module-12) → [13](/anuxlab/deep-learning-systems/wiki/Module-13) | RNN/LSTM, seq2seq, attention | explain vanishing gradients and attention weights |
| 11–12 | [14](/anuxlab/deep-learning-systems/wiki/Module-14) → [15](/anuxlab/deep-learning-systems/wiki/Module-15) | Transformers and positions | implement multi-head attention; derive RoPE's relative property |
| 13 | [16](/anuxlab/deep-learning-systems/wiki/Module-16) → [17](/anuxlab/deep-learning-systems/wiki/Module-17) | autoencoders, contrastive learning | implement InfoNCE |
| 14 | [24](/anuxlab/deep-learning-systems/wiki/Module-24) | evaluation and responsible practice | evaluate a model with calibrated metrics and error analysis |

Then continue with [18](/anuxlab/deep-learning-systems/wiki/Module-18) → [19](/anuxlab/deep-learning-systems/wiki/Module-19) → [20](/anuxlab/deep-learning-systems/wiki/Module-20) → [21](/anuxlab/deep-learning-systems/wiki/Module-21) → [22](/anuxlab/deep-learning-systems/wiki/Module-22) → [23](/anuxlab/deep-learning-systems/wiki/Module-23) in any order of interest.

## Path B — Practitioner fast track (6 weeks)

For readers who already train models. Skim derivations; focus on *Implementation*, *Pitfalls* and *Q&A*.

[01](/anuxlab/deep-learning-systems/wiki/Module-01) → [07](/anuxlab/deep-learning-systems/wiki/Module-07) → [08](/anuxlab/deep-learning-systems/wiki/Module-08) → [09](/anuxlab/deep-learning-systems/wiki/Module-09) → [10](/anuxlab/deep-learning-systems/wiki/Module-10) → [11](/anuxlab/deep-learning-systems/wiki/Module-11) → [14](/anuxlab/deep-learning-systems/wiki/Module-14) → [22](/anuxlab/deep-learning-systems/wiki/Module-22) → [23](/anuxlab/deep-learning-systems/wiki/Module-23) → [24](/anuxlab/deep-learning-systems/wiki/Module-24)

**Checkpoint:** fine-tune a pretrained model with LoRA, report calibrated metrics with confidence intervals, and explain every hyperparameter you chose.

## Path C — Generative modelling track

[03](/anuxlab/deep-learning-systems/wiki/Module-03) → [16](/anuxlab/deep-learning-systems/wiki/Module-16) → [18](/anuxlab/deep-learning-systems/wiki/Module-18) → [19](/anuxlab/deep-learning-systems/wiki/Module-19) → [20](/anuxlab/deep-learning-systems/wiki/Module-20) → [17](/anuxlab/deep-learning-systems/wiki/Module-17) → [23](/anuxlab/deep-learning-systems/wiki/Module-23)

Why this order: probability and KL ([03](/anuxlab/deep-learning-systems/wiki/Module-03)) → latent-variable models ([16](/anuxlab/deep-learning-systems/wiki/Module-16) → [18](/anuxlab/deep-learning-systems/wiki/Module-18)) → adversarial ([19](/anuxlab/deep-learning-systems/wiki/Module-19)) and score-based ([20](/anuxlab/deep-learning-systems/wiki/Module-20)) generation → contrastive embeddings ([17](/anuxlab/deep-learning-systems/wiki/Module-17)) → multimodal LLMs ([23](/anuxlab/deep-learning-systems/wiki/Module-23)).

**Checkpoint:** derive the ELBO, the optimal GAN discriminator and the DDPM noise-prediction loss on one page, and state what each model trades off.

## Path D — Sequence and NLP track

[03](/anuxlab/deep-learning-systems/wiki/Module-03) → [06](/anuxlab/deep-learning-systems/wiki/Module-06) → [07](/anuxlab/deep-learning-systems/wiki/Module-07) → [08](/anuxlab/deep-learning-systems/wiki/Module-08) → [09](/anuxlab/deep-learning-systems/wiki/Module-09) → [10](/anuxlab/deep-learning-systems/wiki/Module-10) → [12](/anuxlab/deep-learning-systems/wiki/Module-12) → [13](/anuxlab/deep-learning-systems/wiki/Module-13) → [14](/anuxlab/deep-learning-systems/wiki/Module-14) → [15](/anuxlab/deep-learning-systems/wiki/Module-15) → [22](/anuxlab/deep-learning-systems/wiki/Module-22) → [23](/anuxlab/deep-learning-systems/wiki/Module-23)

**Checkpoint:** compute the parameters and KV-cache memory of a Transformer decoder, and explain pre-LN, RoPE and grouped-query attention.

## Path E — Theory and research track

Go deep on derivations and *Advanced topics*: [01](/anuxlab/deep-learning-systems/wiki/Module-01) → [02](/anuxlab/deep-learning-systems/wiki/Module-02) → [03](/anuxlab/deep-learning-systems/wiki/Module-03) (rigorous), then [08](/anuxlab/deep-learning-systems/wiki/Module-08) → [10](/anuxlab/deep-learning-systems/wiki/Module-10) → [18](/anuxlab/deep-learning-systems/wiki/Module-18) → [20](/anuxlab/deep-learning-systems/wiki/Module-20) → [21](/anuxlab/deep-learning-systems/wiki/Module-21); read the primary sources in each chapter's reading list.

**Checkpoint:** reproduce a published derivation (e.g. the Novikoff convergence bound, the Chinchilla compute accounting, or DDIM) from memory.

## Self-assessment

After each part, answer the module Q&A from memory and use the [Question bank](/anuxlab/deep-learning-systems/wiki/Question-Bank) integrative problems. If you cannot explain an answer aloud in two minutes, revisit the chapter's *Core concepts*.
