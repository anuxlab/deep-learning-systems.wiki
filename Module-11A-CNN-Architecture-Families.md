# CNN Architecture Families: LeNet, AlexNet, VGG, Inception, ResNet and EfficientNet

**Parent:** [[Module-11|Convolutional Neural Networks]]

## Why a separate page?

Convolution operations are the foundation; architecture families explain how researchers organize depth, width, connectivity, receptive fields and compute. Compare architectures by design motivation rather than memorizing names.

## Architecture progression

- **LeNet-5:** early convolution, subsampling and fully connected layers for document recognition.
- **AlexNet:** deeper CNN, ReLU, dropout, data augmentation and GPU training at ImageNet scale.
- **VGG:** repeated small 3x3 convolutions and simple depth scaling.
- **Inception/GoogLeNet:** parallel multi-scale branches with 1x1 bottlenecks.
- **ResNet:** identity shortcuts and residual learning.
- **DenseNet:** feature reuse through dense connectivity.
- **EfficientNet:** compound scaling of depth, width and resolution.

## Residual learning

A residual block learns a correction:
$$
y=F(x,W)+x.
$$
If dimensions differ, use a projection shortcut $y=F(x,W)+W_sx$.

## Conceptual comparison

```mermaid
flowchart TD
  A[CNN design objective] --> B[Increase depth: VGG]
  A --> C[Parallel multi-scale: Inception]
  A --> D[Identity shortcuts: ResNet]
  A --> E[Dense feature reuse: DenseNet]
  A --> F[Compound scaling: EfficientNet]
```

## Reading and visual sources

- LeCun et al. (1998), LeNet/CNN: http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf
- Krizhevsky et al. (2012), AlexNet: https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks
- Simonyan & Zisserman (2015), VGG: https://arxiv.org/abs/1409.1556
- Szegedy et al. (2015), Inception: https://arxiv.org/abs/1409.4842
- He et al. (2015/2016), ResNet: https://arxiv.org/abs/1512.03385
- Huang et al. (2016), DenseNet: https://arxiv.org/abs/1608.06993
- Tan & Le (2019), EfficientNet: https://arxiv.org/abs/1905.11946

## Experiment

Implement a plain CNN and a residual CNN with similar parameter budgets. Compare optimization stability, accuracy, training time, memory and parameter count.

