# Deep Learning Wiki

## From Mathematical Foundations to Advanced Research

This wiki is a structured roadmap for learning deep learning from first principles. It combines the topics represented in the course material with prerequisite mathematics and selected advanced extensions.

### Learning philosophy
Study every method through: **problem and motivation → mathematical formulation → architecture and data flow → implementation → experiments → limitations and research directions**.

### Six parts, 24 modules
1. **Mathematical and theoretical foundations:** linear algebra; calculus; probability and information theory; biological/MP neurons and perceptrons; activations and expressivity.
2. **Learning and optimization:** losses and ERM; feedforward networks and backpropagation; optimization and loss landscapes; initialization and normalization; regularization and generalization.
3. **Core architectures:** CNNs; RNN/LSTM/GRU; sequence-to-sequence and attention; Transformers; positional encoding.
4. **Representation and generation:** autoencoders; self-supervised/contrastive learning; VAEs; GANs; diffusion/DDPM.
5. **Specialized modern learning:** GNN/GCN; transfer learning and foundation models; LLMs and multimodal learning.
6. **Research practice:** evaluation, explainability, robustness and efficiency.


### How to use
Start with [[Curriculum-Map|Curriculum Map]], [[Cross-Module-Concept-Map|Cross-Module Concept Map]], then [[Learning-Path|Learning Path]] and [[Mathematical-Foundations|Mathematical Foundations]]. Each module page contains a detailed checklist, learning outcomes, mathematical expectations, implementation ideas and completion criteria.

> This is the initial documentation/wiki layer. It is not a claim that all notebooks, experiments, proofs or trained models have already been implemented.



## How the documentation is organized

The 24 module pages are the primary explanations and the source of truth for their concepts. Focused submodules are retained only when a substantial topic benefits from a separate treatment. Other pages support the modules through exercises, implementation guidance, research directions and references.

**Write once, reference everywhere:** when a mathematical or technical concept is explained in one module, other modules link to that explanation and focus on its application rather than repeating the full derivation. Module pages include prerequisite and onward-connection links to support this.

## Technical depth and navigation

The 24 curriculum modules now include mathematical formulations, worked reasoning examples, implementation guidance, failure modes, research directions and Mermaid flowcharts. Topic-specific pages are split out where the scope is broad enough to justify an independent treatment. In particular, Graph Neural Networks and LLMs have dedicated subtopic pages.

## Reading mathematics and diagrams

- Use `$...$` for inline mathematics and `$$...$$` for display equations.
- Use fenced `mermaid` blocks for flowcharts, sequence diagrams and architecture diagrams.
- Use fenced code blocks with a language label for code.
- See [[Visual-Resources-and-Diagram-Standards]] for rendering and attribution rules.

## Content status

The Wiki is a detailed technical learning resource and authoring base. It does not claim that every implementation, benchmark, trained model or experimental result has already been completed. Practical work should be marked complete only after code, tests, configuration and results are committed.


## Focused study paths for the first ten modules

The first two curriculum parts now have additional topic-specific pages so readers can enter directly at the concept they want to study:

- [[Foundations-Submodule-Index|Mathematical & Theoretical Foundations — focused submodule index]]
- [[Learning-Optimization-Submodule-Index|Learning & Optimization — focused submodule index]]

Each submodule title identifies its subject explicitly. The parent modules remain the main curriculum structure; the new pages provide deeper, more focused navigation.
