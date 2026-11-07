# Module 11: Convolutional Neural Networks and Advanced CNN Architectures

**Level:** Intermediate  
**Status:** Introductory technical chapter with supporting lessons and learning resources

## Module purpose
This module is a self-contained learning unit within the larger Deep Learning curriculum. Its purpose is to build understanding from motivation and prerequisites through mathematical reasoning, implementation and critical evaluation.


## Introduction and conceptual foundation

Convolutional networks exploit local connectivity and shared filters to process grid-structured data such as images. Convolution produces feature maps; stacking layers builds increasingly broad receptive fields and hierarchical features.

### How the ideas develop

Learn convolution indexing, channels, padding, stride and output dimensions. Calculate receptive fields and pooling effects. Then compare LeNet, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet, focusing on their architectural motivations.

### What the reader should be able to explain

By the end of this module, a reader should be able to define its central objects, explain the motivation behind its main methods, interpret the governing equations, work through a small example, and identify assumptions and limitations. The goal is understanding the mechanism—not memorizing a list of terms.

## Learning outcomes
- Calculate output shapes and parameter counts.
- Explain receptive field and weight sharing.
- Compare plain and residual networks.

## Prerequisites and connections

Modules 01, 05–10 provide the tensor, activation, training and regularization foundations used by CNNs.

**Useful background**
- [[Module-01|Module 01: Tensor Mathematics]]
- [[Module-05|Module 05: Activation Functions]]
- [[Module-07|Module 07: Backpropagation]]
- [[Module-09|Module 09: Normalization]]
- [[Module-10|Module 10: Regularization]]

**Where these ideas are used next**
- [[Module-12|Module 12: Recurrent Neural Networks]]
- [[Module-14|Module 14: Transformers and Vision Models]]
- [[Module-21|Module 21: Graph Neural Networks]]

## Navigation
- [[Module-11-Lesson-Map|Lesson Map]]
- [[Module-11-Important-Lessons|Important Lessons and Formula Checklist]]
- [[Module-11-Numericals-and-Exercises|Numericals and Exercises]]
- [[Module-11-Implementation-Roadmap|Implementation Roadmap]]
- [[Module-11-Research-Extensions|Research Extensions]]
- [[Module-11-convolutional-neural-networks-advanced-cnn-architectures|Master curriculum module specification]]

## Topic-wise lessons
1. [[Module-11-Lesson-01|Fully connected versus convolutional models]]
2. [[Module-11-Lesson-02|Image grids, channels, filters and feature maps]]
3. [[Module-11-Lesson-03|1D, 2D and 3D convolution]]
4. [[Module-11-Lesson-04|Kernel size, stride, padding, dilation and output sizes]]
5. [[Module-11-Lesson-05|Receptive field and parameter count]]
6. [[Module-11-Lesson-06|Max/average pooling and downsampling]]
7. [[Module-11-Lesson-07|Flattening and classification heads]]
8. [[Module-11-Lesson-08|Convolution backprop and shared-filter gradient accumulation]]
9. [[Module-11-Lesson-09|Locality, weight sharing and translation equivariance]]
10. [[Module-11-Lesson-10|LeNet-5, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet]]
11. [[Module-11-Lesson-11|Depthwise separable convolution, MobileNet, ShuffleNet and ConvNeXt]]
12. [[Module-11-Lesson-12|1D signals and 3D video/volumetric data]]
13. [[Module-11-Lesson-13|MNIST, CIFAR-10/100, ImageNet, COCO and PASCAL VOC]]

## How to complete this module
1. Study the lessons in prerequisite order.
2. Write a notation sheet and derive central equations.
3. Solve at least one hand-worked example per major mechanism.
4. Implement core operations where appropriate.
5. Verify outputs and gradients.
6. Complete conceptual and coding exercises.
7. Record limitations and research extensions.

## Completion status
- [ ] Conceptual understanding
- [ ] Mathematical derivations
- [ ] Worked numerical examples
- [ ] NumPy implementation (where applicable)
- [ ] PyTorch implementation (where applicable)
- [ ] Tests and numerical verification
- [ ] Experiments and interpretation
- [ ] Revision and self-assessment


## Independent deep-dive

- [[Module-11A-CNN-Architecture-Families|CNN Architecture Families]]

## Technical chapter

### 1. Why this area matters

CNNs exploit local connectivity and shared filters. Convolution layers learn spatial feature detectors; pooling or strided operations reduce resolution; deeper layers combine local patterns into larger receptive fields. Architectures such as LeNet, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet make different trade-offs in depth, width, connectivity and compute.

### 2. Core mathematical formulation

For a 2-D convolution with input channels C_in and output channels C_out:
$$
Y_{n,o,i,j}=\sum_{c=1}^{C_{in}}\sum_{u,v}
W_{o,c,u,v}X_{n,c,i+u,j+v}.
$$

Output height:
$$
H_{out}=\left\lfloor\frac{H+2P-D(K-1)-1}{S}\right\rfloor+1.
$$

A residual block computes $y=F(x)+x$ (or a projection when shapes differ).

### 3. Worked reasoning example

For input height 32, kernel 3, padding 1, stride 1 and dilation 1, output height is 32. With stride 2, it becomes 16. Always compute spatial dimensions before implementing a stack.

### 4. Conceptual flow

```mermaid
flowchart LR
  A[Image tensor] --> B[Convolution + activation]
  B --> C[Pooling or strided convolution]
  C --> D[Deeper feature maps]
  D --> E[Global pooling / classifier]
  E --> F[Class scores]
```

### 5. Implementation and verification

Implement a small convolution manually for a tiny array, then compare with `torch.nn.Conv2d`. Verify padding, stride, channel order and parameter count. Use hooks to inspect intermediate feature-map shapes.

### 6. Common failure modes and misconceptions

Convolution libraries often implement cross-correlation rather than mathematically flipped convolution. Padding conventions differ. Pooling is not equivalent to convolution. Translation equivariance is not full translation invariance.

### 7. Advanced and research directions

Study depthwise separable convolution, grouped convolution, feature pyramids, ConvNeXt, vision transformers and neural architecture scaling.

### 8. Suggested practical assignment

1. Reproduce the smallest mathematical example by hand.
2. Implement the central operation using NumPy.
3. Implement the same operation using PyTorch.
4. Compare outputs and gradients with numerical tolerances.
5. Change one assumption or hyperparameter and document what changes.
6. Record environment, random seed, data split, compute budget and limitations.

### 9. Completion criteria

- [ ] Explain the motivation and assumptions without notes.
- [ ] Derive the principal equations and define every symbol.
- [ ] Complete at least one worked numerical example.
- [ ] Trace tensor shapes through the computation.
- [ ] Implement and test the central mechanism.
- [ ] Explain at least two failure modes.
- [ ] Read one primary paper and summarize its contribution and limitations.


> **Content status:** This page now contains a technical chapter and a practical learning specification. The linked lesson pages provide focused subtopic treatment; experiments are not claimed complete until their result logs are added.
