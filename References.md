# References and Further Reading

The bibliography separates foundational research papers from implementation documentation. A citation does not imply that a paper's method is implemented in this repository.

## Textbooks and structured references

1. Goodfellow, Bengio & Courville, *Deep Learning* (2016): https://www.deeplearningbook.org/
2. Prince, *Understanding Deep Learning* (2023): https://udlbook.github.io/udlbook/
3. Bishop & Bishop, *Deep Learning: Foundations and Concepts* (2024).
4. Murphy, *Probabilistic Machine Learning*: https://probml.github.io/pml-book/
5. Jurafsky & Martin, *Speech and Language Processing*: https://web.stanford.edu/~jurafsky/slp3/

## Foundations, optimization and architectures

- McCulloch & Pitts (1943), *A logical calculus of the ideas immanent in nervous activity*: https://doi.org/10.1007/BF02478259
- Rosenblatt (1958), *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*.
- Rumelhart, Hinton & Williams (1986), *Learning representations by back-propagating errors*: https://doi.org/10.1038/323533a0
- LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition*: http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf
- Kingma & Ba (2014), *Adam: A Method for Stochastic Optimization*: https://arxiv.org/abs/1412.6980
- Ioffe & Szegedy (2015), *Batch Normalization*: https://arxiv.org/abs/1502.03167
- He et al. (2016), *Deep Residual Learning for Image Recognition*: https://arxiv.org/abs/1512.03385
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*: https://doi.org/10.1162/neco.1997.9.8.1735
- Bahdanau, Cho & Bengio (2015), *Neural Machine Translation by Jointly Learning to Align and Translate*: https://arxiv.org/abs/1409.0473
- Vaswani et al. (2017), *Attention Is All You Need*: https://arxiv.org/abs/1706.03762

## Representation and generative learning

- Hinton & Salakhutdinov (2006), *Reducing the Dimensionality of Data with Neural Networks*: https://doi.org/10.1126/science.1127647
- Kingma & Welling (2014), *Auto-Encoding Variational Bayes*: https://arxiv.org/abs/1312.6114
- Goodfellow et al. (2014), *Generative Adversarial Nets*: https://arxiv.org/abs/1406.2661
- Chen et al. (2020), *A Simple Framework for Contrastive Learning of Visual Representations*: https://arxiv.org/abs/2002.05709
- Ho, Jain & Abbeel (2020), *Denoising Diffusion Probabilistic Models*: https://arxiv.org/abs/2006.11239
- Nichol & Dhariwal (2021), *Improved Denoising Diffusion Probabilistic Models*: https://arxiv.org/abs/2102.09672

## Graph learning

- Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*: https://arxiv.org/abs/1609.02907
- Hamilton, Ying & Leskovec (2017), *Inductive Representation Learning on Large Graphs*: https://arxiv.org/abs/1706.02216
- Veličković et al. (2018), *Graph Attention Networks*: https://arxiv.org/abs/1710.10903
- Xu et al. (2019), *How Powerful are Graph Neural Networks?*: https://arxiv.org/abs/1810.00826

## Transformers, LLMs and multimodal learning

- Devlin et al. (2018), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*: https://arxiv.org/abs/1810.04805
- Brown et al. (2020), *Language Models are Few-Shot Learners*: https://arxiv.org/abs/2005.14165
- Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision*: https://arxiv.org/abs/2103.00020
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685
- Dettmers et al. (2023), *QLoRA*: https://arxiv.org/abs/2305.14314
- Rafailov et al. (2023), *Direct Preference Optimization*: https://arxiv.org/abs/2305.18290
- Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*: https://arxiv.org/abs/2203.15556

## Official implementation documentation

- NumPy: https://numpy.org/doc/
- PyTorch: https://pytorch.org/docs/stable/
- PyTorch autograd: https://pytorch.org/docs/stable/autograd.html
- PyTorch tutorials: https://pytorch.org/tutorials/
- scikit-learn: https://scikit-learn.org/stable/
- PyTorch Geometric: https://pytorch-geometric.readthedocs.io/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Hugging Face Datasets: https://huggingface.co/docs/datasets/
- vLLM: https://docs.vllm.ai/

## Citation and research discipline

For each paper, record:
1. Problem and motivation.
2. Main contribution relative to prior work.
3. Mathematical objective and assumptions.
4. Architecture and training procedure.
5. Datasets, metrics and compute setting.
6. Limitations, follow-up work and reproducibility status.

Use primary papers for historical and technical claims. Use official framework documentation for API behaviour. For rapidly changing tooling, record the documentation version and access date in the relevant experiment log.
