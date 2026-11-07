# Deep Learning Systems Wiki — Rebuilt Content Edition

This package contains the complete GitHub Wiki source. The 24 primary module pages have been rewritten as substantive introductory chapters rather than generic navigation templates.

## Structure
- 6 curriculum parts
- 24 primary modules
- focused submodules retained where they add distinct depth
- lesson maps, exercises, implementation roadmaps and research extensions
- cross-module concept map and global navigation

## Editorial policy
Write once, reference everywhere. The primary module is the source of truth; other pages link to it. Supplementary pages have distinct roles and are not intended to duplicate the main theory.

## Source basis
Course-specific topics are grounded in the supplied mid-term and end-term lecture PDFs. Prerequisite mathematics and clearly identified modern extensions supplement that scope.

## Deploy
Extract the contents into the GitHub Wiki git repository, then commit and push. GitHub Wiki supports one global `_Sidebar.md`.


## Mathematical notation and rendering

Use GitHub-supported Markdown math delimiters consistently: `$...$` for inline mathematics and `$$...$$` on separate lines for display equations. Keep equations out of inline code spans and fenced code blocks. Escape literal currency signs where they could be interpreted as math delimiters. Define symbols and tensor dimensions immediately after a displayed equation. Use fenced `mermaid` blocks for diagrams. Preview representative pages in the GitHub Wiki renderer before merging.
