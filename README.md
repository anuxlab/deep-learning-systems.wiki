# Deep Learning Wiki — Expanded Technical Edition

This package contains the expanded Markdown pages for the GitHub Wiki.

## Publish to GitHub Wiki

1. Open the repository Wiki and choose **Clone this wiki locally**.
2. Clone the Wiki Git repository.
3. Extract this ZIP and copy all `.md` files into the cloned Wiki repository root.
4. Commit and push.

The Wiki uses one global `_Sidebar.md`. Topic-based headings group the curriculum; module and lesson pages provide local navigation.

## What is included

- 24 expanded technical module pages.
- 268 expanded lesson pages with focused explanations, mathematical context, worked reasoning, implementation guidance, pitfalls and exercises.
- Independent deep-dive pages for CNN architecture families, Transformer blocks, contrastive/metric learning, GAN variants, diffusion processes, Graph Neural Networks and LLM subdomains.
- GitHub-compatible mathematical notation and Mermaid flowcharts.
- Expanded research bibliography and diagram/image attribution standards.
- Source-coverage and extension labels.

## Rendering conventions

- Inline math: `$...$`
- Display math: `$$...$$`
- Diagrams: fenced `mermaid` blocks
- Code: fenced blocks with language identifiers

See [[Visual-Resources-and-Diagram-Standards]] in the Wiki for details.

## Academic and implementation integrity

The supplied course materials define the course-core baseline. Added mathematics and modern methods are labelled as foundations or extensions. A cited paper is not evidence that its method has been implemented. Mark an implementation or experiment complete only after code, tests, configuration and results are committed.
