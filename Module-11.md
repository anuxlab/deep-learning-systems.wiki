# Module 11: Convolutional Neural Networks and Advanced CNN Architectures

**Curriculum part:** Core Neural Network Architectures  
**Study level:** Intermediate  
**Content status:** Substantive introductory chapter; supporting exercises and implementations are maintained separately.

## 1. Why this module matters

CNNs exploit spatial locality and weight sharing. A filter detects local patterns and reuses parameters across spatial positions.

## 2. Learning objectives

After studying this module, you should be able to:

- Explain the central problem and assumptions of the methods covered.
- Interpret the principal mathematical objects, equations and tensor dimensions.
- Work through a small numerical example without relying on a framework.
- Implement or verify the central operation using NumPy or PyTorch.
- Identify failure modes and select appropriate follow-up material.

## 3. Prerequisites and connections

**Prerequisites:** Modules 01, 05–10.

The module follows the principle *write once, reference everywhere*. Foundational derivations are maintained in their primary module; later modules focus on how those ideas are used rather than repeating the full derivation.

## 4. Core concepts and theory

A convolution combines a local spatial patch across input channels. Many libraries implement cross-correlation but call it convolution. Padding controls border handling; stride changes resolution; dilation expands receptive field. Pooling or strided convolution downsamples. Weight sharing reduces parameters and gives translation equivariance away from boundaries, not full translation invariance. The receptive field is the input region influencing an output. LeNet, AlexNet, VGG, Inception, ResNet, DenseNet and EfficientNet illustrate architectural progress in depth, parallel branches, skip connections, dense connectivity and scaling.

## 5. Mathematical formulation

A compact form of the central operation is:

$$
H_{\mathrm{out}}=\left\lfloor\frac{H+2P-D(k-1)-1}{S}+1\right\rfloor
$$

`H_out=floor((H+2P−D(k−1)−1)/S+1)`. Parameters=`C_out(C_in·k_H·k_W+1)` including bias.

The equations above define the main computational objects. When implementing them, specify tensor shapes, reduction axes, normalization conventions and whether a loss is summed or averaged. Those details determine the actual computation.

## 6. Worked numerical reasoning

For 32×32 input, 3×3 kernel, stride 1 and padding 1, output remains 32×32. With 3 input and 16 output channels, parameters are 16(3×3×3+1)=448.

Use the example as a check on notation and implementation. Change one input at a time and verify how the output changes; this is often more informative than immediately moving to a large dataset.

## 7. Computational workflow

```mermaid
flowchart TD
    A[Define the problem and data] --> B[Identify mathematical objects]
    B --> C[Write equations and tensor shapes]
    C --> D[Work through a small numerical case]
    D --> E[Implement the operation]
    E --> F[Verify outputs and gradients]
    F --> G[Evaluate limitations and connect to later modules]
```

## 8. Implementation and verification

Implement one cross-correlation output by hand and compare with a framework. Print shapes after each block. Compare parameter counts with a dense layer and train a small CNN on MNIST or CIFAR.

A good implementation sequence is:

1. Write the operation in plain mathematical notation.
2. Calculate a tiny example by hand.
3. Implement the operation with NumPy.
4. Compare against a trusted PyTorch operation.
5. Add shape and numerical assertions.
6. Only then run a larger experiment.

See the [implementation roadmap](Module-11-Implementation-Roadmap) for a module-specific progression.

## 9. Common misconceptions and failure modes

Padding and stride alter output size. A CNN is not automatically translation invariant. Flattening too early destroys spatial structure and may greatly increase parameters.

## 10. Advanced directions

Study depthwise/grouped/dilated/deformable convolution, feature pyramids, modern ConvNets and residual design.

These are extensions beyond the minimum conceptual foundation. Treat them as directions for further reading or experiments, not as claims that an implementation or benchmark is already complete.

## 11. Focused pages and practice

This module is best studied as one integrated chapter; the lesson map divides the reading sequence without duplicating the theory.

- [Lesson map](Module-11-Lesson-Map) — recommended reading order.
- [Numerical exercises and practice](Module-11-Numericals-and-Exercises) — problems to test understanding.
- [Implementation roadmap](Module-11-Implementation-Roadmap) — coding progression.
- [Research extensions](Module-11-Research-Extensions) — selected directions beyond the core.

## 12. Where this concept is used

- [Module 16: Autoencoders and Representation Learning](Module-16) — see how this concept is used in a later architecture or research setting.
- [Module 17: Self-Supervised, Contrastive and Metric Learning](Module-17) — see how this concept is used in a later architecture or research setting.
- [Module 22: Transfer Learning, Domain Adaptation and Foundation Models](Module-22) — see how this concept is used in a later architecture or research setting.
- [Module 24: Evaluation, Explainability, Robustness and Efficient Deep Learning](Module-24) — see how this concept is used in a later architecture or research setting.

## 13. Scope and content provenance

The original course material is the primary basis for the course topics in this curriculum. Mathematical prerequisites are included to make the course topics understandable from first principles. Additional modern methods are identified as extensions where appropriate. The chapter does not imply that every proposed coding exercise or research experiment has already been executed.

## 15. Selected references

These sources provide canonical starting points for the concepts in this chapter. They are not a claim that every extension listed above is covered by the original course material.

- LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
- Krizhevsky, A., Sutskever, I., & Hinton, G. (2012). ImageNet classification with deep convolutional neural networks. NeurIPS.
- He, K., et al. (2016). Deep residual learning for image recognition. CVPR.

## 16. Completion criteria

- Explain the main ideas in your own words.
- Re-derive the central equations and check dimensions.
- Solve the worked example independently.
- Complete at least one numerical exercise.
- Implement and verify the central operation.
- Explain at least two limitations or failure modes.
- Follow the cross-module links relevant to your learning path.

---

**Next:** Continue to the [lesson map](Module-11-Lesson-Map) or return to the [curriculum map](Curriculum-Map).
