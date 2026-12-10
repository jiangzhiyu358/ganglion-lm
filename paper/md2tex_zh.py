"""Convert weu_preprint_zh.md into paper/zh/main.tex (ctexart, XeLaTeX).

One-off converter so the Chinese manuscript and its LaTeX build stay in sync.
Order of operations matters: protect math/code -> escape -> inject LaTeX.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "weu_preprint_zh.md")
OUT_DIR = os.path.join(HERE, "zh")
OUT = os.path.join(OUT_DIR, "main.tex")

PREAMBLE = r"""\documentclass[11pt]{ctexart}
\usepackage[margin=2.3cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{array}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\setmainfont{Times New Roman}
\setmonofont{Consolas}
\linespread{1.12}
\setlength{\parskip}{0.35em}
\setlength{\emergencystretch}{2em}

\title{WEU：把权重发射做成运行时带宽旋钮\\[2pt]
\large Weight Emission Unit：一个算子内 ANN 学权重、SNN 决定发不发送}
\author{蒋志宇\\
中粮家佳康（河南）有限公司\\
\texttt{jzy\_88967@163.com}}
\date{2026-12-08}

\begin{document}
\maketitle
"""

POSTAMBLE = "\n\\end{document}\n"

# unicode -> macro, used inside math
UNI_MATH = [
    ("⌈", r"\lceil "), ("⌉", r"\rceil "),
    ("≈", r"\approx "), ("≤", r"\leq "), ("≥", r"\geq "),
    ("≠", r"\neq "), ("±", r"\pm "), ("×", r"\times "),
    ("→", r"\rightarrow "), ("∈", r"\in "), ("⊙", r"\odot "),
    ("ρ", r"\rho "), ("Δ", r"\Delta "), ("λ", r"\lambda "),
    ("α", r"\alpha "), ("β", r"\beta "), ("σ", r"\sigma "),
    ("τ", r"\tau "), ("ε", r"\varepsilon "), ("φ", r"\phi "),
    ("δ", r"\delta "),
]

# same list, wrapped in math mode for plain text
UNI_TEXT = [(a, "$" + b.strip() + "$") for a, b in UNI_MATH]
UNI_TEXT += [("§", r"\S{}"), ("~", r"$\sim$"), ("～", r"$\sim$")]

SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}",
    "^": r"\textasciicircum{}", "$": r"\$",
}

MARK = "\u0001"


def protect(text):
    """Pull code spans and math out before any other rewriting."""
    stores = []

    def stash(kind, body):
        stores.append((kind, body))
        return "{}{}{}{}".format(MARK, kind, len(stores) - 1, MARK)

    text = re.sub(r"\$\$(.+?)\$\$", lambda m: stash("D", m.group(1)), text, flags=re.S)
    text = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", lambda m: stash("M", m.group(1)), text)
    text = re.sub(r"`([^`]+)`", lambda m: stash("C", m.group(1)), text)
    return text, stores


def escape(s):
    return "".join(SPECIAL.get(ch, ch) for ch in s)


def restore(text, stores):
    def rep(m):
        kind, idx = m.group(1), int(m.group(2))
        k, body = stores[idx]
        if k == "C":
            if body.isascii():
                return r"\path{" + body + "}"
            body = escape(body)
            for a, b in UNI_TEXT:
                body = body.replace(a, b)
            return r"\texttt{" + body + "}"
        body = body.replace("\\*", "*")
        for a, b in UNI_MATH:
            body = body.replace(a, b)
        body = body.strip()
        if k == "D":
            return "\\[\n" + body + "\n\\]"
        return "$" + body + "$"

    return re.sub(MARK + r"([MDC])(\d+)" + MARK, rep, text)


def inline(raw):
    """Markdown inline markup -> LaTeX for one logical line/paragraph."""
    text, stores = protect(raw)
    text = text.replace("ρ\\*", MARK + "RHOS" + MARK)
    text = text.replace("\\*", MARK + "AST" + MARK)
    text = escape(text)
    for a, b in UNI_TEXT:
        text = text.replace(a, b)
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: r"\textbf{" + m.group(1) + "}", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", lambda m: r"\textit{" + m.group(1) + "}", text)
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]",
                  lambda m: r"\cite{" + m.group(1).replace(" ", "") + "}", text)
    text = text.replace(MARK + "RHOS" + MARK, r"$\rho^{*}$")
    text = text.replace(MARK + "AST" + MARK, r"$^{*}$")
    return restore(text, stores)


def convert():
    text = open(SRC, encoding="utf-8").read()
    # straight double quotes -> CJK quotes so XeLaTeX does not render them as ''
    text = re.sub(r'"([^"\n]*)"', "\u201c\\1\u201d", text)
    raw = text.split("\n")
    start = 0
    for i, l in enumerate(raw):
        if l.strip() == "---":
            start = i + 1
            break
    lines = raw[start:]

    out = []
    para = []
    state = {"list": None}
    in_refs = False
    abstract_open = False
    ref_notes = []

    def flush():
        if para:
            out.append(inline(" ".join(para)))
            para.clear()

    def end_list():
        if state["list"]:
            out.append("\\end{" + state["list"] + "}")
            state["list"] = None

    def close_abstract():
        nonlocal abstract_open
        if abstract_open:
            out.append("\\end{abstract}")
            abstract_open = False

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if s == "---":
            flush()
            end_list()
            i += 1
            continue

        if s.startswith("$$"):
            flush()
            end_list()
            if s.endswith("$$") and len(s) > 4:
                text = s[2:-2].strip()
                i += 1
            else:
                body = [s[2:]]
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    body.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    body.append(lines[i].strip().split("$$")[0])
                    i += 1
                text = " ".join(body).strip()
            text = text.replace("\\*", "*")
            for a, b in UNI_MATH:
                text = text.replace(a, b)
            out.append("\\[\n" + text + "\n\\]")
            i += 1
            continue

        if s.startswith("!["):
            flush()
            end_list()
            m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            alt, path = m.group(1), m.group(2).replace("figs/zh/", "../figs/zh/")
            out.append("\\begin{figure}[htbp]\n\\centering")
            out.append("\\includegraphics[width=0.92\\textwidth]{" + path + "}")
            out.append("\\caption{" + escape(alt) + "}")
            out.append("\\end{figure}")
            i += 1
            continue

        if s.startswith("|"):
            flush()
            end_list()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            rows = [r for r in rows if not re.match(r"^\|[\s:\-|]+\|$", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            ncol = max(len(c) for c in cells)
            out.append("\\begin{table}[htbp]\n\\centering\n\\small")
            out.append("\\resizebox{\\textwidth}{!}{%")
            out.append("\\begin{tabular}{" + "l" * ncol + "}\n\\toprule")
            for r_idx, row in enumerate(cells):
                row = row + [""] * (ncol - len(row))
                out.append(" & ".join(inline(c) for c in row) + " \\\\")
                if r_idx == 0:
                    out.append("\\midrule")
            out.append("\\bottomrule\n\\end{tabular}}")
            out.append("\\end{table}")
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", s)
        if m:
            flush()
            end_list()
            level, title = len(m.group(1)), m.group(2).strip()
            plain = title
            title = re.sub(r"^\d+(\.\d+)*\.?\s+", "", title)
            title_tex = inline(title)
            if plain == "摘要":
                out.append("\\begin{abstract}")
                abstract_open = True
            elif plain == "参考文献":
                close_abstract()
                out.append("\\begin{thebibliography}{99}")
                in_refs = True
            elif plain == "致谢":
                close_abstract()
                out.append("\\section*{" + title_tex + "}")
            else:
                close_abstract()
                cmd = {1: "section", 2: "section", 3: "subsection"}[level]
                out.append("\\" + cmd + "{" + title_tex + "}")
            i += 1
            continue

        if in_refs:
            if not s:
                i += 1
                continue
            m = re.match(r"^\[(\d+)\]\s+(.*)$", s)
            if m:
                body = m.group(2).replace("*", "")
                out.append("\\bibitem{" + m.group(1) + "} " + inline(body))
            else:
                ref_notes.append(inline(s))
            i += 1
            continue

        m_item = re.match(r"^-\s+(.*)$", s)
        m_num = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m_item or m_num:
            flush()
            kind = "itemize" if m_item else "enumerate"
            if state["list"] != kind:
                end_list()
                out.append("\\begin{" + kind + "}")
                state["list"] = kind
            body = m_item.group(1) if m_item else m_num.group(2)
            out.append("\\item " + inline(body))
            i += 1
            continue

        if not s:
            flush()
            end_list()
            i += 1
            continue

        para.append(s)
        i += 1

    flush()
    end_list()
    close_abstract()
    if in_refs:
        out.append("\\end{thebibliography}")
        for note in ref_notes:
            out.append("\\noindent\\small " + note)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(PREAMBLE)
        f.write("\n\n".join(out))
        f.write(POSTAMBLE)
    print("wrote", OUT, len(out), "blocks")


if __name__ == "__main__":
    convert()
