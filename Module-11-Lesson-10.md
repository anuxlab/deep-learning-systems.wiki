[[Module-11|Module 11 home]] | [[Module-11-Lesson-09|← Previous lesson]] | [[Module-11-Lesson-11|Next lesson →]]

# Lesson 10: LeNet-5, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet

**Parent module:** Module 11 — Convolutional Neural Networks and Advanced CNN Architectures  
**Scope:** Course Core + Advanced Extension

## Learning purpose
Understand this concept as part of the larger module. Begin with its motivation and prerequisite ideas before moving to equations or implementation.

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
Document the relevant equations and derive them step by step. Include at least one numerical example that can be checked manually. If the concept is not primarily mathematical, explain its algorithmic or architectural mechanism instead.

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
Consult the module references and the original/authoritative source for this topic. Add citations when this lesson is expanded into a full textbook page.


---

[[Module-11|Module 11 home]] | [[Module-11-Lesson-09|← Previous lesson]] | [[Module-11-Lesson-11|Next lesson →]]


## Focused technical explanation

### Concept and role

**LeNet-5, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet** should be understood in relation to the central problem of Module 11: CNNs exploit local connectivity and shared filters. Convolution layers learn spatial feature detectors; pooling or strided operations reduce resolution; deeper layers combine local patterns into larger receptive fields. Architectures such as LeNet, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet make different trade-offs in depth, width, connectivity and compute.

### Mathematical connection

The following equations are the principal mathematical framework for this module. Select the terms that directly apply to this lesson and define all symbols before using them.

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

### How to reason through the topic

For input height 32, kernel 3, padding 1, stride 1 and dilation 1, output height is 32. With stride 2, it becomes 16. Always compute spatial dimensions before implementing a stack.

### Practical verification

Implement a small convolution manually for a tiny array, then compare with `torch.nn.Conv2d`. Verify padding, stride, channel order and parameter count. Use hooks to inspect intermediate feature-map shapes.

### Misconceptions to avoid

Convolution libraries often implement cross-correlation rather than mathematically flipped convolution. Padding conventions differ. Pooling is not equivalent to convolution. Translation equivariance is not full translation invariance.

### Exercises

1. Give a precise definition of **LeNet-5, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet** and state its assumptions.
2. Construct a minimal numerical example and solve it by hand.
3. Implement the operation for a small input and print every intermediate tensor shape.
4. Compare the implementation against an independent calculation.
5. Describe one failure mode and one research-level extension.

### Reading and provenance

This lesson belongs to the Module 11 curriculum. Its scope classification on this page distinguishes course-core content from foundations and extensions. Consult the module's reference list and the primary paper for the exact historical formulation.
