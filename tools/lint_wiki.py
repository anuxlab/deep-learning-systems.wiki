#!/usr/bin/env python3
"""Lint a GitHub-wiki checkout: links, anchors, images, math and Mermaid hazards.
Usage: python3 tools/lint_wiki.py [wiki_dir]      (exit code 1 if any error is found)
"""
import glob, os, re, sys, collections

root = sys.argv[1] if len(sys.argv) > 1 else "."
files = sorted(glob.glob(os.path.join(root, "*.md")))
pages = {os.path.basename(f)[:-3]: f for f in files}
errors, warns = [], []
BLOCKED = {"operatorname", "DeclareMathOperator", "newcommand", "renewcommand", "def", "require", "href", "url", "class", "style",
           "cssId", "unicode", "tfrac", "dfrac", "texttt", "textstyle", "bm", "boldsymbol", "lesssim", "varnothing"}   # rejected or unverified on GitHub
UNICODE_MATH = "√Σ∈∇∂ᵀ²₂ⁿ≈≤≥∑∫∞→×εθλ"

def slug(h):
    h = re.sub(r"<[^>]+>", "", h).strip().lower()
    h = re.sub(r"[^\w\- ]", "", h)
    return h.replace(" ", "-")

def strip_code(t):
    t = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
    return re.sub(r"`[^`\n]*`", "``", t)          # inline code spans

anchors = {}
for name, f in pages.items():
    seen = collections.Counter(); s = set()
    for h in re.findall(r"^#{1,6} +(.+?)\s*$", strip_code(open(f, encoding="utf8").read()), re.M):
        sl = slug(h); n = seen[sl]; seen[sl] += 1
        s.add(sl if n == 0 else f"{sl}-{n}")
        if n: errors.append(f"{name}: duplicate heading slug '{sl}'")
    anchors[name] = s

for name, f in pages.items():
    raw = open(f, encoding="utf8").read()
    # --- GitHub-robust syntax: math must be written $`...`$ (inline) or in ```math fences (display)
    plain = strip_code(raw)
    for m in re.finditer(r"(?<!\$)\$([^$\n]+)\$(?!\$)", re.sub(r"\$\$.*?\$\$", "", plain, flags=re.S)):
        if re.search(r"[_*\\]", m.group(1)): errors.append(f"{name}: plain $...$ with _ * or \\ can be mangled by Markdown; use $`...`$ -> {m.group(0)[:50]}")
    if "$$" in plain: errors.append(f"{name}: bare $$ block; use a ```math fence")
    # normalise the robust syntax back to plain $ form so the remaining checks can run
    raw = re.sub(r"```math\n(.*?)\n```", lambda m: "$$\n" + m.group(1) + "\n$$", raw, flags=re.S)
    raw = re.sub(r"\$`([^`\n]+)`\$", lambda m: "$" + m.group(1) + "$", raw)
    body = strip_code(raw)
    # ---- links
    for m in re.finditer(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)\)", body):
        u = m.group(1)
        if re.match(r"(https?:|mailto:)", u): continue
        u = re.sub(r"^/[^/]+/[^/]+/wiki/", "", u)               # root-relative wiki path -> page name
        page, _, frag = u.partition("#")
        page = page or name
        if page.endswith(".md"): page = page[:-3]
        if page not in pages: errors.append(f"{name}: broken link -> {u}")
        elif frag and frag not in anchors[page]: errors.append(f"{name}: broken anchor -> {u}")
    for m in re.finditer(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]", body):
        if m.group(1).strip() not in pages: errors.append(f"{name}: broken wiki link -> [[{m.group(1)}]]")
    for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)\)", body):
        u = re.sub(r"^https://raw\.githubusercontent\.com/wiki/[^/]+/[^/]+/", "", m.group(1))
        if not re.match(r"https?:", u) and not os.path.exists(os.path.join(root, u)):
            errors.append(f"{name}: missing image {m.group(1)}")
    # ---- math
    nodisp = re.sub(r"\$\$.*?\$\$", lambda m: "\n" * m.group(0).count("\n"), body, flags=re.S)
    if body.count("$$") % 2: errors.append(f"{name}: unbalanced $$")
    for i, line in enumerate(nodisp.split("\n"), 1):
        if "$" not in line and not any(c in line for c in UNICODE_MATH) and "\\mid\\mid" not in line: continue
        l2 = line.replace("\\$", "")
        if l2.count("$") % 2: errors.append(f"{name}:{i}: odd number of $ in line")
        for m in re.finditer(r"\$([^$]+)\$", l2):
            c = m.group(1)
            if c != c.strip(): errors.append(f"{name}:{i}: space padding inside inline math: ${c}$")
            if "|" in c and line.lstrip().startswith("|"): errors.append(f"{name}:{i}: '|' inside math in a table row")
            if "\\mathbf{\\beta}" in c or "\\mid\\mid" in c: errors.append(f"{name}:{i}: bad macro in ${c[:40]}$")
        outside = re.sub(r"\$[^$]+\$", "", l2); outside = re.sub(r"`[^`]*`", "", outside)
        if any(c in outside for c in UNICODE_MATH if c not in "θλε→×²") and not outside.lstrip().startswith("|"):
            warns.append(f"{name}:{i}: unicode math symbol outside $...$")
    for mm in re.findall(r"\$\$(.*?)\$\$", body, re.S) + re.findall(r"(?<!\$)\$([^$\n]+)\$(?!\$)", nodisp):
        for mac in set(re.findall(r"\\([A-Za-z]+)", mm)) & BLOCKED:
            errors.append(f"{name}: macro \\{mac} is not allowed by GitHub's math renderer (in: {mm.strip()[:50]})")
    for m in re.finditer(r"\\begin\{(align|eqnarray|equation)\*?\}", body):
        errors.append(f"{name}: use aligned inside $$, not {m.group(1)}")
    # ---- mermaid
    for m in re.finditer(r"```mermaid\n(.*?)```", raw, re.S):
        g = m.group(1).strip().split("\n")[0].split()[0]
        if g not in ("flowchart", "graph", "sequenceDiagram", "classDiagram", "stateDiagram-v2", "erDiagram", "gantt", "mindmap"):
            errors.append(f"{name}: unknown mermaid diagram type '{g}'")
        if "$" in m.group(1): errors.append(f"{name}: '$' inside mermaid block")
    if raw.count("```") % 2: errors.append(f"{name}: unbalanced code fences")
    if body.count("<details>") != body.count("</details>"): errors.append(f"{name}: unbalanced <details>")

for w in warns[:50]: print("WARN ", w)
for e in errors: print("ERROR", e)
print(f"\n{len(files)} pages checked: {len(errors)} errors, {len(warns)} warnings")
sys.exit(1 if errors else 0)
