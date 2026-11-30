#!/usr/bin/env python3
"""OSDI '27 Paper Quality, Page-Budget, De-AI-fication & Anonymity Linter."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path("/root/RIFT-Writing")
MAIN_PDF = ROOT / "main.pdf"
MAIN_LOG = ROOT / "main.log"
BODY_DIR = ROOT / "body"

# Banned AI boilerplate + AGENTS.md forbidden vocabulary (case-insensitive whole-word/phrase)
BANNED_WORDS = [
    # AI boilerplate idioms
    r"\bdelve\b", r"\bcrucial\b", r"\bpivotal\b", r"\bvital\b", r"\bparamount\b",
    r"\bcomprehensive\b", r"\brobust\b", r"\bseamless(?:ly)?\b", r"\bholistic\b",
    r"\bleverage[sd]?\b", r"\bleveraging\b", r"\bfoster(?:s|ed|ing)?\b",
    r"\bunderscore[sd]?\b", r"\bunlock[sd]?\b", r"\bflagship\b",
    r"\btaken together\b", r"\bin summary\b", r"\bnot only\b.{0,80}\bbut also\b",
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
LEAK_RE = re.compile(r"/root/|/data/|github\.com|gitlab\.com|ee1c97f|4e96f0e|4ee51d9", re.IGNORECASE)


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def lint_tex_files() -> List[str]:
    issues = []
    tex_files = sorted(BODY_DIR.glob("*.tex"))
    for p in tex_files:
        raw = p.read_text(errors="ignore")
        txt = strip_comments(raw)

        # Zero \todo
        if r"\todo" in txt:
            issues.append(f"[TODO] {p.name} contains \\todo")

        # Zero negative \vspace
        if re.search(r"\\vspace\*?\{-", txt):
            issues.append(f"[FORMAT] {p.name} contains negative \\vspace")

        # Zero leaks
        for m in LEAK_RE.finditer(txt):
            issues.append(f"[ANONYMITY] {p.name}: potential leak '{m.group(0)}'")

        # Zero GPU shorthand (8G/16G/64G/128G)
        for m in GPU_SHORTHAND_RE.finditer(txt):
            # Ignore 100G RoCE if ever matched (pattern excludes 100G anyway)
            issues.append(f"[SHORTHAND] {p.name}: GPU shorthand '{m.group(0)}' (use 'N~GPUs')")

        # Banned AI & blacklist vocabulary
        for pat in BANNED_WORDS:
            for m in re.finditer(pat, txt, flags=re.IGNORECASE | re.DOTALL):
                snippet = m.group(0).replace("\n", " ")[:60]
                issues.append(f"[BANNED] {p.name}: matched '{snippet}'")

        # Paragraph contrast transition count <= 2
        paras = re.split(r"\n\s*\n", txt)
        for idx, para in enumerate(paras, 1):
            # Skip tables/figures/equations/algorithms
            if re.search(r"\\begin\{(?:table|figure|equation|algorithm|itemize|enumerate)", para):
                continue
            contrasts = CONTRAST_RE.findall(para)
            if len(contrasts) > 2:
                issues.append(f"[CONTRAST] {p.name} para #{idx}: {len(contrasts)} contrast transitions ({contrasts})")

    return issues


def check_pdf_and_log() -> Tuple[List[str], dict]:
    issues = []
    info = {}
    log = MAIN_LOG.read_text(errors="ignore") if MAIN_LOG.exists() else ""

    overfull = re.findall(r"Overfull \\hbox.*", log)
    undef = re.findall(r"(?:Reference|Citation) .* undefined|There were undefined references", log)
    if overfull:
        issues.append(f"[LATEX] {len(overfull)} Overfull \\hbox warnings: {overfull[:5]}")
    if undef:
        issues.append(f"[LATEX] {len(undef)} undefined refs/citations: {undef[:5]}")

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

    # Estimate per-section start page
    sec_starts = []
    for pno, txt in enumerate(pages[:body_pages], 1):
        for m in re.finditer(r"(?m)^(\d+)\s+([A-Z][A-Za-z &\-]+)$", txt):
            sec_starts.append((int(m.group(1)), m.group(2).strip(), pno))
    info["sections"] = sec_starts

    return issues, info


def main():
    issues = lint_tex_files()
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
        print("\nALL OSDI '27 CHECKS PASSED (0 errors, 0 Overfull hboxes, 0 banned words, <= 12 body pages).")


if __name__ == "__main__":
    main()
