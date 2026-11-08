# Cross-Module Concept Map

How the modules depend on each other, and which ideas keep coming back.

## Dependency graph

```mermaid
flowchart TD
    M01["01 Linear algebra"] --> M02["02 Calculus & autodiff"]
    M01 --> M21["21 Graph networks"]
    M03["03 Probability & information"] --> M06["06 Losses & GD"]
    M02 --> M07["07 MLPs & backprop"]
    M04["04 Perceptrons"] --> M05["05 Activations"]
    M05 --> M07
    M06 --> M07
    M07 --> M08["08 Optimization"]
    M08 --> M09["09 Init & normalization"]
    M09 --> M10["10 Regularization"]
    M07 --> M11["11 CNNs"]
    M07 --> M12["12 RNN / LSTM / GRU"]
    M12 --> M13["13 Seq2seq & attention"]
    M13 --> M14["14 Transformers"]
    M09 --> M14
    M14 --> M15["15 Positional encoding"]
    M03 --> M16["16 Autoencoders"]
    M16 --> M17["17 Contrastive learning"]
    M16 --> M18["18 VAEs"]
    M18 --> M20["20 Diffusion"]
    M03 --> M19["19 GANs"]
    M11 --> M20
    M14 --> M20
    M14 --> M21
    M10 --> M22["22 Transfer & foundation models"]
    M14 --> M23["23 LLMs & multimodal"]
    M15 --> M23
    M17 --> M23
    M22 --> M23
    M10 --> M24["24 Evaluation & responsible practice"]
    M23 --> M24
```

*Original diagram. Arrows mean "is a prerequisite for".*

## Ideas that recur

| Idea | Where it appears | Why it matters |
|---|---|---|
| Chain rule / reverse-mode autodiff | [02](Module-02), [07](Module-07), [12](Module-12) (BPTT), [18](Module-18) (reparameterization) | the single algorithm behind all training |
| Maximum likelihood = cross-entropy = KL | [03](Module-03), [06](Module-06), [13](Module-13), [23](Module-23) | explains almost every loss function |
| Gradient flow and identity paths | [05](Module-05), [09](Module-09), [12](Module-12) (LSTM), [14](Module-14) | why deep and long models are trainable |
| Attention as soft lookup | [13](Module-13), [14](Module-14), [21](Module-21) (GAT), [20](Module-20) (cross-attention) | content-based routing of information |
| Low-rank structure | [01](Module-01), [16](Module-16) (PCA), [22](Module-22) (LoRA), [23](Module-23) | compression and efficient adaptation |
| Softmax over candidates | [05](Module-05), [14](Module-14), [17](Module-17) (InfoNCE), [23](Module-23) | turns scores into choices |
| Noise as a training signal | [10](Module-10) (dropout), [16](Module-16) (DAE), [20](Module-20) (diffusion) | regularization and generative modelling |
| Divergences between distributions | [03](Module-03), [18](Module-18) (KL), [19](Module-19) (JS, Wasserstein) | what generative models actually minimise |
| Equivariance and weight sharing | [11](Module-11), [12](Module-12), [21](Module-21) | inductive bias for data structure |
| Scale: data, parameters, compute | [10](Module-10), [22](Module-22), [23](Module-23) | scaling laws and compute-optimal training |
