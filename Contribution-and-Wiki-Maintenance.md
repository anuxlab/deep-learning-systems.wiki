# Contribution and Wiki Maintenance

## Documentation rules
- Preserve the 24-module master curriculum unless a change is justified.
- Use the scope labels `Course Core`, `Essential Foundation` and `Advanced Extension`.
- Do not claim a topic appears in a lecture source unless it is present there.
- Define symbols and tensor dimensions in equations.
- Cite borrowed diagrams, datasets, code and claims.
- Report implementation status honestly.

## Suggested issue labels
`curriculum`, `mathematical-foundation`, `implementation`, `experiment`, `bug`, `documentation`, `research-extension`, `needs-validation`.

## Pull request checklist
- Scope label and prerequisites are clear.
- Equations define symbols and dimensions.
- Code runs from a clean environment.
- Tests or numerical checks are included.
- Dataset source and license are documented.
- Results are reproducible and unaltered.
- Limitations and deviations are reported.
- References are included.


## Mathematical notation and rendering

Use GitHub-supported Markdown math delimiters consistently: `$...$` for inline mathematics and `$$...$$` on separate lines for display equations. Keep equations out of inline code spans and fenced code blocks. Escape literal currency signs where they could be interpreted as math delimiters. Define symbols and tensor dimensions immediately after a displayed equation. Use fenced `mermaid` blocks for diagrams. Preview representative pages in the GitHub Wiki renderer before merging.
