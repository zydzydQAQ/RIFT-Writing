#!/usr/bin/env python3
"""OSDI '27 Paper Quality, Page-Budget, SSOT, De-AI-fication & Anonymity Linter."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
MAIN_PDF = ROOT / "main.pdf"
MAIN_LOG = ROOT / "main.log"
MAIN_BLG = ROOT / "main.blg"
BODY_DIR = ROOT / "body"
GEN_METRICS = ROOT / "generated/generated_metrics.tex"
HOTCRP_MD = ROOT / "HOTCRP_ABSTRACT.md"

# Banned AI boilerplate + AGENTS.md forbidden vocabulary (case-insensitive whole-word/phrase)
BANNED_WORDS = [
    # AI boilerplate idioms + morphological variants
    r"\bdelve[sd]?\b", r"\bdelving\b", r"\bcrucial(?:ly)?\b", r"\bpivotal\b",
    r"\bvital(?:ly)?\b", r"\bparamount\b", r"\bcomprehensive(?:ly)?\b",
    r"\brobust(?:ness|ly)?\b", r"\bseamless(?:ly)?\b", r"\bholistic(?:ally)?\b",
    r"\bleverage[sd]?\b", r"\bleveraging\b", r"\bfoster(?:s|ed|ing)?\b",
    r"\bunderscore[sd]?\b", r"\bunderscoring\b", r"\bunlock[sd]?\b", r"\bunlocking\b",
    r"\bflagship\b", r"\btaken together\b", r"\bin summary\b",
    r"\bnot only\b", r"\blandscape\b",
    r"\bparadigm shift\b", r"\bgame[- ]changer\b", r"\bsynergy\b",
    r"\bmoreover\b", r"\bfurthermore\b", r"\bmeanwhile\b", r"\bconversely\b",
    # Subjective / emotional / filler / absolutist blacklist from AGENTS.md
    r"\bobviously\b", r"\bclearly\b", r"\bnaturally\b", r"\beasily\b",
    r"\bsimply\b", r"\bhardly\b", r"\bevidently\b", r"\bundoubtedly\b",
    r"\bproud(?:ly)?\b", r"\bhappy\b", r"\bunfortunately\b", r"\bfortunately\b",
    r"\bluckily\b", r"\bsadly\b", r"\binterestingly\b", r"\bsurprisingly\b",
    r"\bamazingly\b", r"\bshockingly\b", r"\bremarkably\b",
    r"\bactually\b", r"\bin fact\b", r"\bas a matter of fact\b",
    r"\bto be exact\b", r"\bnotably\b", r"\bthis means that\b",
    r"\bit is worth noting\b", r"\bneedless to say\b",
    r"\babsolutely\b", r"\bdefinitely\b", r"\btotally\b", r"\bcompletely\b",
    r"\bnever\b", r"\balways\b", r"\bmust\b",
]

GPU_SHORTHAND_RE = re.compile(r"(?<![A-Za-z0-9/\\-])(?:2|4|8|16|32|64|128)G\b")
CONTRAST_RE = re.compile(
    r"\b(?:however|yet|but|whereas|although|though|still|nevertheless|nonetheless|in contrast|on the other hand)\b",
    re.IGNORECASE,
)
LEAK_RE = re.compile(
    r"/root/|/data/|github\.com|gitlab\.com|ee1c97f|4e96f0e|4ee51d9|d9c2ea5|4a66b7b|bae9841|c6fb8dd|752da9e|8401eee|71ec6cf|d5aae61|8c7474a|5c295d7|dc7e023|fa70ed1|19b7d24|3abaea5|c3d2ec2|e3b9654",
    re.IGNORECASE,
)
MATH_UNBRACED_COMMA_RE = re.compile(r"\$[^$]*\d,\d{3}[^$]*\$")
VERT_RULE_RE = re.compile(r"\\begin\{tabular\}\{[^}]*\|[^}]*\}")


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def load_ssot_macros() -> Dict[str, str]:
    sysname = "RiftServe"
    main_tex = ROOT / "main.tex"
    if main_tex.exists():
        m_sys = re.search(r"\\newcommand\{\\sysname\}\{([^}]+)\}", main_tex.read_text(errors="ignore"))
        if m_sys:
            sysname = m_sys.group(1).strip()
    macros = {"sysname": sysname}
    if GEN_METRICS.exists():
        for line in GEN_METRICS.read_text(errors="ignore").splitlines():
            m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line.strip())
            if m:
                macros[m.group(1)] = m.group(2).replace("{,}", ",")
    return macros


def expand_abstract_tex(tex: str, macros: Dict[str, str]) -> str:
    s = strip_comments(tex)
    for k, v in sorted(macros.items(), key=lambda x: -len(x[0])):
        s = re.sub(rf"\\{k}(?:\{{\}}|\b)", v, s)
    s = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", s)
    s = re.sub(r"\\(?:emph|texttt|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("{,}", ",").replace("~", " ").replace(r"\,", " ")
    s = s.replace(r"\%", "%").replace(r"\ ", " ").replace(r"\_", "_")
    s = s.replace(r"\times", "x").replace(r"{\sim}", "~")
    s = s.replace(r"\mathrm{ms}", "ms").replace(r"\mathrm{W}", "W").replace(r"\mu\mathrm{s}", "us")
    s = s.replace(r"\mathrm{GB/s}", "GB/s")
    s = s.replace(r"\sigma", "sigma").replace(r"\theta", "theta")
    s = s.replace("---", "\u2014").replace("--", "\u2013").replace("$", "")
    return re.sub(r"\s+", " ", s).strip()


def lint_tex_and_hotcrp() -> List[str]:
    issues = []
    tex_files = sorted(BODY_DIR.glob("*.tex"))
    for p in tex_files:
        raw = p.read_text(errors="ignore")
        txt = strip_comments(raw)

        if r"\todo" in txt:
            issues.append(f"[TODO] {p.name} contains \\todo")
        if re.search(r"\\vspace\*?\{-", txt):
            issues.append(f"[FORMAT] {p.name} contains negative \\vspace")
        if VERT_RULE_RE.search(txt):
            issues.append(f"[TABLE] {p.name} contains vertical rules in tabular")
        if r"\arraystretch" in txt:
            issues.append(f"[TABLE] {p.name} overrides \\arraystretch")
        for m in LEAK_RE.finditer(txt):
            issues.append(f"[ANONYMITY] {p.name}: potential leak '{m.group(0)}'")
        for m in GPU_SHORTHAND_RE.finditer(txt):
            issues.append(f"[SHORTHAND] {p.name}: GPU shorthand '{m.group(0)}' (use 'N~GPUs')")
        for m in MATH_UNBRACED_COMMA_RE.finditer(txt):
            issues.append(f"[MATH-COMMA] {p.name}: unbraced thousands comma in math mode '{m.group(0)[:50]}'")
        for pat in BANNED_WORDS:
            for m in re.finditer(pat, txt, flags=re.IGNORECASE | re.DOTALL):
                snippet = m.group(0).replace("\n", " ")[:60]
                issues.append(f"[BANNED] {p.name}: matched '{snippet}'")

        # Paragraph contrast transition count <= 2
        paras = re.split(r"\n\s*\n", txt)
        for idx, para in enumerate(paras, 1):
            if re.search(r"\\begin\{(?:table|figure|equation|algorithm|itemize|enumerate)", para):
                continue
            contrasts = CONTRAST_RE.findall(para)
            if len(contrasts) > 2:
                issues.append(f"[CONTRAST] {p.name} para #{idx}: {len(contrasts)} contrast transitions ({contrasts})")

    # Check HOTCRP_ABSTRACT.md parity and banned words
    if HOTCRP_MD.exists():
        h_lines = HOTCRP_MD.read_text(errors="ignore").splitlines()
        h_body = re.sub(r"\s+", " ", " ".join(l.strip() for l in h_lines[6:] if l.strip())).strip()
        for pat in BANNED_WORDS:
            for m in re.finditer(pat, h_body, flags=re.IGNORECASE):
                issues.append(f"[BANNED-HOTCRP] HOTCRP_ABSTRACT.md matched '{m.group(0)}'")
        macros = load_ssot_macros()
        t_body = expand_abstract_tex((BODY_DIR / "00-abstract.tex").read_text(errors="ignore"), macros)
        if h_body != t_body:
            issues.append("[HOTCRP-PARITY] HOTCRP_ABSTRACT.md diverges from macro-expanded body/00-abstract.tex")

    return issues


def check_pdf_and_log() -> Tuple[List[str], dict]:
    issues = []
    info = {}
    log = MAIN_LOG.read_text(errors="ignore") if MAIN_LOG.exists() else ""
    blg = MAIN_BLG.read_text(errors="ignore") if MAIN_BLG.exists() else ""

    overfull_h = re.findall(r"Overfull \\hbox.*", log)
    overfull_v = re.findall(r"Overfull \\vbox.*", log)
    bad_10000 = re.findall(r"Underfull \\[hv]box \(badness 10000\).*", log)
    undef = re.findall(r"(?:Reference|Citation) .* undefined|There were undefined references", log)
    href_warn = re.findall(r"Package hyperref Warning:.*", log)
    bib_warn = re.findall(r"Warning--.*", blg)
    if overfull_h:
        issues.append(f"[LATEX] {len(overfull_h)} Overfull \\hbox warnings: {overfull_h[:5]}")
    if overfull_v:
        issues.append(f"[LATEX] {len(overfull_v)} Overfull \\vbox warnings: {overfull_v[:5]}")
    if bad_10000:
        issues.append(f"[LATEX] {len(bad_10000)} Underfull badness 10000 warnings: {bad_10000[:5]}")
    if undef:
        issues.append(f"[LATEX] {len(undef)} undefined refs/citations: {undef[:5]}")
    if href_warn:
        issues.append(f"[HYPERREF] {len(href_warn)} hyperref warnings: {href_warn[:3]}")
    if bib_warn:
        issues.append(f"[BIBTEX] {len(bib_warn)} BibTeX warnings: {bib_warn[:3]}")

    # Check PDF metadata for anonymity
    pinfo = subprocess.check_output(["pdfinfo", str(MAIN_PDF)], text=True, errors="ignore")
    for field in ("Author:", "Title:", "Subject:", "Keywords:"):
        for line in pinfo.splitlines():
            if line.startswith(field):
                val = line[len(field):].strip()
                if val and LEAK_RE.search(val):
                    issues.append(f"[PDF-META] Leak in {field} {val}")

    pdf_txt = subprocess.check_output(["pdftotext", str(MAIN_PDF), "-"], text=True, errors="ignore")
    pages = [p for p in pdf_txt.split("\f") if p.strip()]
    total_pages = len(pages)
    ref_page = next((i for i, t in enumerate(pages, 1) if re.search(r"(?m)^References\s*$", t)), None)
    body_pages = (ref_page - 1) if ref_page else total_pages
    info["total_pages"] = total_pages
    info["ref_page"] = ref_page
    info["body_pages"] = body_pages

    if body_pages > 12:
        issues.append(f"[PAGELIMIT] Main body is {body_pages} pages (strict OSDI limit <= 12)")
    if "TODO" in pdf_txt:
        issues.append("[TODO] Compiled PDF contains 'TODO'")
    for m in LEAK_RE.finditer(pdf_txt):
        issues.append(f"[ANONYMITY-PDF] Compiled PDF contains '{m.group(0)}'")
    for m in GPU_SHORTHAND_RE.finditer("\n".join(pages[:body_pages])):
        issues.append(f"[SHORTHAND-PDF] Compiled PDF body contains GPU shorthand '{m.group(0)}'")

    # Check compiled body text for comma-space artifact inside 4+ digit numbers (e.g., "2, 520")
    body_txt = "\n".join(pages[:body_pages])
    for m in re.finditer(r"(?<!,\s)\b\d{1,3},\s+\d{3}\b", body_txt):
        ctx = body_txt[max(0, m.start() - 18):m.end() + 18].replace("\n", " ")
        # Skip genuine numeric lists like "16, 32, 64, 128"
        if re.search(r"\b\d+,\s+\d+,\s+\d+", ctx):
            continue
        issues.append(f"[COMMA-SPACE-PDF] '{m.group(0)}' in '...{ctx}...'")

    # Extract exact section page starts from main.aux labels
    sec_keys = [
        ("sec:intro", "Introduction"), ("sec:bg", "Background"), ("sec:mot", "Motivation"),
        ("sec:design", "Design"), ("sec:impl", "Implementation"), ("sec:eval", "Evaluation"),
        ("sec:disc", "Discussion"), ("sec:related", "Related Work"), ("sec:conc", "Conclusion"),
    ]
    aux = (ROOT / "main.aux").read_text(errors="ignore") if (ROOT / "main.aux").exists() else ""
    sec_starts = []
    for key, title in sec_keys:
        m = re.search(rf"\\newlabel\{{{re.escape(key)}\}}\{{\{{(\d+)\}}\{{(\d+)\}}", aux)
        if m:
            sec_starts.append((int(m.group(1)), title, int(m.group(2))))
    info["sections"] = sec_starts

    return issues, info


def main():
    issues = lint_tex_and_hotcrp()
    pdf_issues, info = check_pdf_and_log()
    issues.extend(pdf_issues)

    print(f"Total PDF pages : {info.get('total_pages')}")
    print(f"Main body pages : {info.get('body_pages')} (OSDI limit <= 12, References start: p.{info.get('ref_page')})")
    if info.get("sections"):
        print("Section page starts:")
        for num, title, pno in info["sections"]:
            print(f"  Sec. {num} ({title}): p.{pno}")

    if issues:
        print(f"\nFAILED with {len(issues)} issue(s):")
        for it in issues:
            print("  -", it)
        sys.exit(1)
    else:
        print("\nALL OSDI '27 CHECKS PASSED (0 errors, 0 Overfull, 0 BibTeX/hyperref warnings, 0 banned words, 0 comma-space, HotCRP parity OK, <= 12 body pages).")


if __name__ == "__main__":
    main()
