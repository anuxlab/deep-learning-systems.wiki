# Module 11: Convolutional Neural Networks and Advanced CNN Architectures

**Level:** Intermediate  
**Scope:** Course Core + Advanced Extension  
**Status:** Planned — initial documentation specification

## Purpose
Build a principled understanding of convolutional neural networks and advanced cnn architectures through intuition, mathematics, computational mechanisms, implementation and critical analysis.

## Learning outcomes
- Calculate output shapes and parameter counts.
- Explain receptive field and weight sharing.
- Compare plain and residual networks.

## Detailed topic and subtopic checklist
- [ ] Fully connected versus convolutional models
- [ ] Image grids, channels, filters and feature maps
- [ ] 1D, 2D and 3D convolution
- [ ] Kernel size, stride, padding, dilation and output sizes
- [ ] Receptive field and parameter count
- [ ] Max/average pooling and downsampling
- [ ] Flattening and classification heads
- [ ] Convolution backprop and shared-filter gradient accumulation
- [ ] Locality, weight sharing and translation equivariance
- [ ] LeNet-5, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet
- [ ] Depthwise separable convolution, MobileNet, ShuffleNet and ConvNeXt
- [ ] 1D signals and 3D video/volumetric data
- [ ] MNIST, CIFAR-10/100, ImageNet, COCO and PASCAL VOC

## Mathematical study requirements
For every central equation:
- Define every symbol, assumption and tensor dimension.
- Derive the expression rather than only quoting it.
- Work through a small numerical example by hand.
- Identify limiting cases and failure conditions.
- Discuss numerical stability where relevant.

Use the shared [Mathematical Foundations](Mathematical-Foundations.md) page as a prerequisite reference.

## Implementation expectations
- Implement convolution/pooling on small arrays.
- Build a PyTorch CNN and inspect shapes.
- Compare baseline and residual model.

## Critical interpretation
Convolution is a structured local operation; stride and pooling change resolution and information.

## Advanced extensions
Detection/segmentation backbones, deformable convolution and vision foundation models.

## Suggested deliverables
- Concept summary and notation table.
- Mathematical derivation and worked numerical example.
- Architecture or computational-flow diagram.
- Focused notebook with incremental cells.
- Tests or numerical checks for the core operation.
- Short experiment report with limitations.
- References to authoritative sources.

## Completion checklist
- [ ] I can explain the motivation without code.
- [ ] I can define the symbols and tensor dimensions.
- [ ] I can derive or explain the central equations.
- [ ] I have solved a small numerical example.
- [ ] I have implemented the core mechanism where appropriate.
- [ ] I have checked outputs, gradients or invariants.
- [ ] I have interpreted experiments and limitations.
- [ ] I have separated course material from extensions.
