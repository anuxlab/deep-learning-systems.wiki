# Changelog

## Rebuild — 2026-11-08

### Why
An audit of the previous revision found that the 244 per-lesson pages (and the lesson-map, exercises, roadmap, research-extension and important-lessons pages) were one template with only the title substituted, so they carried no lesson-specific teaching content; that every module page contained a broken equation (`\mid\midx\mid\mid₂`), skipped section number 14 and shared one identical generic flowchart; and that the sidebar had empty entries and could not reach any lesson. The previous correction report's statement that lessons were "rewritten with topic-specific structure" did not match the page contents.

### Follow-up fix — GitHub math and link compatibility
- GitHub's MathJax rejects some macros that KaTeX accepts. `\operatorname` (94 uses) was replaced by `\mathrm`; `\tfrac`, `\dfrac`, `\texttt`, `\textstyle`, `\lesssim`, `\varnothing` and `\boldsymbol` (now `\mathbf`; Greek symbols are no longer bold) were replaced by basic equivalents; the linter now rejects them.
- Internal links and images are now root-relative / raw URLs so they work from any page, including the wiki root.
- Plain dollar-delimited math was mangled by Markdown emphasis when a formula contained several underscores or backslashes (for example `u_i ... v_j`); 25 inline formulas were affected. All 1,931 inline formulas now use GitHub's code-span form and all 62 display equations use `math` fences, which are parsed before emphasis. The linter now rejects the old form.
- Q&A: the question is now a normal paragraph and only the answer is collapsible, because Markdown and math are not processed inside a `summary` HTML block.

### Added
- **24 fully rewritten chapters** (about 9,000 words of prose plus LaTeX, code and tables) with a fixed structure: overview, beginner intuition, core derivations (one subsection per original curriculum topic), hand-verified worked example, implementation, advanced topics, pitfalls, collapsible Q&A, and sources.
- **209 conceptual questions with answers** plus 10 integrative cross-module problems ([Question Bank](/anuxlab/deep-learning-systems/wiki/Question-Bank)).
- **19 original, computed figures** (`images/`, scripts in `figures/`) and a Mermaid diagram in every chapter ([Figures and attribution](/anuxlab/deep-learning-systems/wiki/Figures-and-Attribution)).
- Collapsible, anchor-aware **sidebar**, a footer, a curriculum map preserving all 244 original topics, five learning paths, a concept dependency graph, a notation cheat sheet, an expanded glossary (92 terms) and aggregated references (248 entries).
- `tools/lint_wiki.py`: link/anchor/image/math/Mermaid validator.

### Fixed
- All math now uses GitHub-compatible LaTeX; no Unicode maths outside `$…$`, no math in code spans, no `|` inside table math.
- Section numbering, duplicate diagrams, inconsistent notation and empty sidebar entries.
- Numerical examples were recomputed by script; two figures (momentum on a quadratic, double descent) were corrected after visual verification.

### Removed (recoverable from git history)
- 244 placeholder lesson pages, 24 lesson maps, 24 exercise pages, 24 implementation-roadmap pages, 24 research-extension pages, 24 important-lessons pages, 39 submodule pages and 24 empty "archived duplicate" stubs. Their curriculum content is preserved in the module chapters and in the [Curriculum map](/anuxlab/deep-learning-systems/wiki/Curriculum-Map).
- Build artefacts: `All-Modules`, two changelogs, `PACKAGE-INVENTORY`, `WIKI-CORRECTION-REPORT`, the two submodule indexes, `.DS_Store`.
- `Visual-Resources-and-Diagram-Standards` (superseded by [Figures and attribution](/anuxlab/deep-learning-systems/wiki/Figures-and-Attribution)).

### Kept
`Implementation-and-Research-Standards`, `Notebook-Roadmap` and `Source-Coverage-and-Extensions` (provenance and plans), with links updated.
