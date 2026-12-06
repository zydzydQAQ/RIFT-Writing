#!/usr/bin/env python3
"""OSDI '27 Paper Quality, Page-Budget, Figure QA, De-AI-fication & Anonymity Linter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
MAIN_PDF = ROOT / "main.pdf"
MAIN_LOG = ROOT / "main.log"
MAIN_BLG = ROOT / "main.blg"
BODY_DIR = ROOT / "body"
REF_BIB = ROOT / "ref.bib"
HOTCRP_MD = ROOT / "HOTCRP_ABSTRACT.md"
ORIGIN_DATA_DIR = ROOT / "origin_data"
ORIGIN_CHECKSUMS_JSON = ORIGIN_DATA_DIR / "checksums.json"

MAX_PARA_COMPILED_LINES = 15
MAX_PARA_CONTRASTS = 2
MAX_SENT_CONTRASTS = 1

# Canonical RiftServe figure registry: classifies every paper figure as Origin (.opju) or Visio (.vsdx)
FIGURE_REGISTRY: Dict[str, Dict[str, str]] = {
    # Origin Data Figures (expects co-located .opju; warns on legacy .opj)
    "figure/01-introduction/fig1b_intro_pareto.pdf": {"kind": "origin", "span": "single"},
    "figure/03-motivation/fig3_clock_coupling_power.pdf": {"kind": "origin", "span": "double"},
    "figure/03-motivation/fig4_crossover_apc.pdf": {"kind": "origin", "span": "double"},
    "figure/06-evaluation/fig7_eval_live_main.pdf": {"kind": "origin", "span": "double"},
    "figure/06-evaluation/fig8_eval_des_ratesweep.pdf": {"kind": "origin", "span": "double"},
    "figure/06-evaluation/fig9_eval_scaleout.pdf": {"kind": "origin", "span": "double"},
    "figure/06-evaluation/fig10_eval_ablation_diurnal.pdf": {"kind": "origin", "span": "double"},
    # Visio Schematic/Flow Figures (expects co-located .vsdx; warns on legacy .vsd)
    "figure/01-introduction/fig1a_paradigms.pdf": {"kind": "visio", "span": "single"},
    "figure/02-background/fig2_llm_dvfs_background.pdf": {"kind": "visio", "span": "single"},
    "figure/04-design/fig5_rift_architecture.pdf": {"kind": "visio", "span": "double"},
    "figure/04-design/fig6_supervisor_shield.pdf": {"kind": "visio", "span": "single"},
}

RASTER_WHITELIST = {"fig4_crossover_apc.pdf"}
MIN_WHITELIST_RASTER_DPI = 300.0
FIG_WIDTH_BOUNDS: Dict[str, Tuple[float, float]] = {
    "single": (210.0, 265.0),  # OSDI \columnwidth = 240.12 pt
    "double": (460.0, 530.0),  # OSDI \textwidth   = 504.0 pt
}
RASTER_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}
INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics\s*(?:\[([^\]]*)\])?\s*\{([^}]+)\}", re.DOTALL)
SCRIPT_GEN_RE = re.compile(r"matplotlib|python|cairo|reportlab|pyplot|seaborn|graphviz", re.IGNORECASE)
FIG_META_LEAK_RE = re.compile(
    r"/root/|/home/|/Users/|/data/|[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|\\\\Users\\\\|\\Users\\|"
    r"Documents and Settings|github\.com|gitlab\.com",
    re.IGNORECASE,
)
_PDFFONTS_TAIL_RE = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<type>CID Type 0C|CID Type 0|CID TrueType|Type 1C \(OT\)|Type 1C|Type 1|Type 3|TrueType \(OT\)|TrueType|unknown)\s+"
    r"(?P<enc>\S+)\s+"
    r"(?P<emb>yes|no)\s+(?P<sub>yes|no)\s+(?P<uni>yes|no)\s+"
    r"(?:\d+\s+\d+|none)\s*$",
    re.IGNORECASE,
)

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
    r"/root/|/home/|/Users/|/data/|[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|\\\\Users\\\\|\\Users\\|"
    r"github\.com|gitlab\.com|bitbucket\.org|"
    r"ee1c97f|4e96f0e|4ee51d9|d9c2ea5|4a66b7b|bae9841|c6fb8dd|752da9e|8401eee|71ec6cf|d5aae61|8c7474a|5c295d7|dc7e023|fa70ed1|19b7d24|3abaea5|c3d2ec2|e3b9654",
    re.IGNORECASE,
)
ANON_SRC_RE = re.compile(
    r"/root/|/home/|/Users/|/data/|[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|\\\\Users\\\\|\\Users\\|"
    r"github\.com|gitlab\.com|bitbucket\.org|\bHEAD:\s*[0-9a-f]{7,}\b|"
    r"ee1c97f|4e96f0e|4ee51d9|d9c2ea5|4a66b7b|bae9841|c6fb8dd|752da9e|8401eee|71ec6cf|d5aae61|8c7474a|5c295d7|dc7e023|fa70ed1|19b7d24|3abaea5|c3d2ec2|e3b9654",
    re.IGNORECASE,
)
MATH_UNBRACED_COMMA_RE = re.compile(r"\$[^$]*\d,\d{3}[^$]*\$")
VERT_RULE_RE = re.compile(r"\\begin\{tabular\}\{[^}]*\|[^}]*\}")
ARXIV_RE = re.compile(r"\barxiv\b", re.IGNORECASE)
LEGACY_METRIC_RE = re.compile(r"\biso(?:-\s*|\s+)slo\b|\bvllm(?:-\s*|\s+)feas", re.IGNORECASE)
NUMERIC_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
ENGLISH_WORD_RE = re.compile(r"\b(?:[A-Za-z]{2,}(?:['-][A-Za-z]+)*|[aAI])\b")

# Abbreviations whose trailing period never terminates a sentence
SENT_ABBREVS = (
    r"vs|e\.g|i\.e|et\s+al|fig|figs|sec|secs|eq|eqs|tab|tabs|alg|algs|"
    r"srv|incl|excl|arith|approx|min|max|norm|cur|req|reqs|orig|cands|"
    r"dr|no|prof|mr|ms|mrs|st|jr|sr|etc|cf|resp|inst|agg|feas|sys|med|"
    r"tok|coloc|interf|amort|cont|ch|dec|wt|mult|inc|trans|out|real|"
    r"est|avg|std|var|num|vol|pp|p|ref|refs|def|thm|lem|prop|cor|app"
)
SENT_ABBREV_RE = re.compile(rf"(?<![A-Za-z])(?:{SENT_ABBREVS})\.$", re.IGNORECASE)
SENT_PROTECT_CMDS = ("texttt", "cite", "ref", "eqref", "label", "url", "href", "includegraphics")


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def _mask_protected_spans(text: str) -> str:
    """Mask sentence punctuation (.?!) inside $...$, protected LaTeX commands, abbreviations, and decimals."""
    out = list(text)
    n = len(out)

    # 1. Mask .?! inside inline/display $...$ math mode (skipping escaped \$)
    i = 0
    in_math = False
    while i < n:
        if out[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if out[i] == "$":
            if i + 1 < n and out[i + 1] == "$":
                in_math = not in_math
                i += 2
                continue
            in_math = not in_math
            i += 1
            continue
        if in_math and out[i] in ".?!":
            out[i] = "\x00" if out[i] == "." else ("\x01" if out[i] == "?" else "\x02")
        i += 1

    # 2. Mask .?! inside protected LaTeX command arguments using balanced-brace scan
    joined = "".join(out)
    cmd_pat = re.compile(r"\\(?:" + "|".join(SENT_PROTECT_CMDS) + r")\s*\{")
    for m in cmd_pat.finditer(joined):
        depth = 1
        j = m.end()
        while j < n and depth > 0:
            if out[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if out[j] == "{":
                depth += 1
            elif out[j] == "}":
                depth -= 1
            elif out[j] in ".?!":
                out[j] = "\x00" if out[j] == "." else ("\x01" if out[j] == "?" else "\x02")
            j += 1

    # 3. Mask explicit LaTeX non-sentence periods (".\ " and ".~") and decimals/versions (3.1, 0.10.1.1)
    s = "".join(out)
    s = re.sub(r"\.(?=\\ )", "\x00", s)
    s = re.sub(r"\.(?=~)", "\x00", s)
    s = re.sub(r"(?<=\d)\.(?=\d)", "\x00", s)
    return s


def _unmask_spans(text: str) -> str:
    return text.replace("\x00", ".").replace("\x01", "?").replace("\x02", "!")


def _replace_display_eq_for_sentences(m: re.Match) -> str:
    body = re.sub(r"\\label\{[^}]*\}", "", m.group(2)).strip()
    return ". " if body.endswith(".") else " "


def _extract_braced_arg(text: str, start_brace: int) -> Tuple[str, int]:
    """Return (content_inside_braces, index_after_closing_brace) for balanced {...}."""
    depth = 0
    i = start_brace
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace + 1 : i], i + 1
        i += 1
    return text[start_brace + 1 :], n


def split_sentences(text: str) -> List[str]:
    """Split LaTeX or plain-text prose accurately into sentences without breaking on decimals/abbrevs/commands."""
    text = re.sub(
        r"\\begin\{(equation|align|gather|multline)\*?\}(.*?)\\end\{\1\*?\}",
        _replace_display_eq_for_sentences,
        text,
        flags=re.DOTALL,
    )

    prefix_sents: List[str] = []
    m_para = re.match(r"^\s*\\paragraph\s*\{", text)
    if m_para:
        heading, after = _extract_braced_arg(text, m_para.end() - 1)
        if heading.strip():
            prefix_sents.append(re.sub(r"\s+", " ", heading.strip()))
        text = text[after:].lstrip()

    masked = _mask_protected_spans(text)
    sents: List[str] = []
    start = 0
    boundary_re = re.compile(r"([.?!])([\"'\)\}\]]*)(\s+)(?=(?:[A-Z0-9$\(\"'\`]|\\[A-Za-z]))")
    for m in boundary_re.finditer(masked):
        punct = m.group(1)
        end_idx = m.end(2)
        if punct == ".":
            prefix = masked[start : m.end(1)]
            if SENT_ABBREV_RE.search(prefix):
                continue
        sent = _unmask_spans(masked[start:end_idx]).strip()
        if sent:
            sents.append(re.sub(r"\s+", " ", sent))
        start = m.end(3)

    tail = _unmask_spans(masked[start:]).strip()
    if tail:
        sents.append(re.sub(r"\s+", " ", tail))
    return prefix_sents + sents


def find_contrasts_in_prose(text: str) -> List[str]:
    """Find contrast transitions while ignoring citation/ref/label keys."""
    clean = re.sub(r"\\(?:cite|ref|eqref|label)\{[^}]*\}", "", text)
    return CONTRAST_RE.findall(clean)


def _blank_preserve_newlines(m: re.Match) -> str:
    return "\n" * m.group(0).count("\n")


def _extract_insightbox_body(text: str) -> Optional[str]:
    m = re.match(r"^\s*\\insightbox\s*\{", text)
    if not m:
        return None
    _, after_title = _extract_braced_arg(text, m.end() - 1)
    rest = text[after_title:].lstrip()
    if not rest.startswith("{"):
        return None
    body, _ = _extract_braced_arg(rest, 0)
    return body.strip()


def _load_sysname() -> str:
    sysname = "RiftServe"
    main_tex = ROOT / "main.tex"
    if main_tex.exists():
        m_sys = re.search(r"\\newcommand\{\\sysname\}\{([^}]+)\}", main_tex.read_text(errors="ignore"))
        if m_sys:
            sysname = m_sys.group(1).strip()
    return sysname


def load_ssot_macros() -> Dict[str, str]:
    """Return SSOT macro map (empty: all SSOT numbers are now plain literals in body/*.tex)."""
    return {}


def expand_abstract_tex(tex: str, macros: Optional[Dict[str, str]] = None) -> str:
    s = strip_comments(tex)
    effective_macros: Dict[str, str] = {"sysname": _load_sysname()}
    if macros:
        effective_macros.update(macros)
    for k, v in sorted(effective_macros.items(), key=lambda x: -len(x[0])):
        s = re.sub(rf"\\{k}(?:\{{\}}|\b)", v, s)
    s = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", s)
    s = re.sub(r"\\(?:emph|texttt|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("{,}", ",").replace("~", " ").replace(r"\,", " ")
    s = s.replace(r"\%", "%").replace(r"\ ", " ").replace(r"\_", "_").replace(r"\&", "&")
    s = s.replace(r"\times", "x").replace(r"{\sim}", "~")
    s = s.replace(r"\geq", ">=").replace(r"\ge", ">=").replace(r"\leq", "<=").replace(r"\le", "<=")
    s = s.replace(r"\mu\mathrm{s}", "us")
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\sigma", "sigma").replace(r"\theta", "theta")
    s = s.replace("---", "\u2014").replace("--", "\u2013").replace("$", "")
    return re.sub(r"\s+", " ", s).strip()


def _strip_tex_for_numeric_density(raw: str, show_ai: bool) -> str:
    """Strip comments, table environments, and LaTeX markup while preserving prose words and numbers."""
    s = strip_comments(raw)
    if not show_ai:
        s = re.sub(r"\\ifshowaidisclosure.*?\\fi", " ", s, flags=re.DOTALL)
    else:
        s = re.sub(r"\\ifshowaidisclosure|\\fi", " ", s)
    s = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", " ", s, flags=re.DOTALL)
    s = re.sub(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{[^}]*\}", " ", s, flags=re.DOTALL)
    s = re.sub(r"\\(?:cite|ref|eqref|label|url)(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:setlength|vspace\*?|hspace\*?)\{[^}]*\}(?:\{[^}]*\})?", " ", s)
    s = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", s)
    s = re.sub(r"\\sysname(?:\{\}|\b)", _load_sysname(), s)
    s = re.sub(r"\\begin\{(?:subfigure|minipage)\}(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\begin\{[^}]+\}(?:\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\end\{[^}]+\}", " ", s)
    s = re.sub(r"\\\\\s*\[[^\]]*\]", " ", s)
    s = s.replace("{,}", ",").replace(r"\%", "%").replace(r"\allowbreak", "").replace(r"\!", "")
    s = (
        s.replace("~", " ")
        .replace(r"\,", " ")
        .replace(r"\;", " ")
        .replace(r"\ ", " ")
        .replace(r"\&", " ")
        .replace(r"\_", " ")
    )
    s = s.replace("---", " ").replace("--", " ")
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    s = re.sub(r"[${}\\]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compute_numeric_density() -> dict:
    """Compute informational prose numeric density (nums / 100 English words) across body/*.tex."""
    main_tex = (ROOT / "main.tex").read_text(errors="ignore") if (ROOT / "main.tex").exists() else ""
    show_ai = r"\showaidisclosuretrue" in main_tex

    per_file: List[dict] = []
    total_words = 0
    total_nums = 0
    for p in sorted(BODY_DIR.glob("*.tex")):
        clean = _strip_tex_for_numeric_density(p.read_text(errors="ignore"), show_ai)
        words = len(ENGLISH_WORD_RE.findall(clean))
        nums = len(NUMERIC_TOKEN_RE.findall(clean))
        per_100w = (100.0 * nums / words) if words > 0 else 0.0
        per_file.append({
            "file": p.name,
            "words": words,
            "nums": nums,
            "per_100w": per_100w,
        })
        total_words += words
        total_nums += nums

    overall = (100.0 * total_nums / total_words) if total_words > 0 else 0.0
    max_entry = max(per_file, key=lambda x: x["per_100w"]) if per_file else None
    return {
        "per_file": per_file,
        "total_words": total_words,
        "total_nums": total_nums,
        "overall_per_100w": overall,
        "max_file": max_entry["file"] if max_entry else "",
        "max_per_100w": max_entry["per_100w"] if max_entry else 0.0,
    }


def lint_tex_and_hotcrp() -> List[str]:
    issues = []
    tex_files = sorted(BODY_DIR.glob("*.tex"))

    # Double-blind anonymity check across main.tex and body/*.tex (INCLUDING comments)
    anon_targets: List[Path] = []
    main_tex = ROOT / "main.tex"
    if main_tex.exists():
        anon_targets.append(main_tex)
    anon_targets.extend(tex_files)
    for ap in anon_targets:
        rel_ap = ap.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(ap.read_text(errors="ignore").splitlines(), 1):
            for m in ANON_SRC_RE.finditer(line):
                issues.append(f"[ANON] {rel_ap}:{lineno}: potential anonymity leak '{m.group(0)}'")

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
        for m in ARXIV_RE.finditer(txt):
            issues.append(f"[ARXIV] {p.name}: forbidden arXiv reference '{m.group(0)}'")
        for m in LEGACY_METRIC_RE.finditer(txt):
            snippet = m.group(0).replace("\n", " ")
            issues.append(f"[LEGACY-METRIC] {p.name}: forbidden legacy metric term '{snippet}'")
        for m in GPU_SHORTHAND_RE.finditer(txt):
            issues.append(f"[SHORTHAND] {p.name}: GPU shorthand '{m.group(0)}' (use 'N~GPUs')")
        for m in MATH_UNBRACED_COMMA_RE.finditer(txt):
            issues.append(f"[MATH-COMMA] {p.name}: unbraced thousands comma in math mode '{m.group(0)[:50]}'")
        for pat in BANNED_WORDS:
            for m in re.finditer(pat, txt, flags=re.IGNORECASE | re.DOTALL):
                snippet = m.group(0).replace("\n", " ")[:60]
                issues.append(f"[BANNED] {p.name}: matched '{snippet}'")

        # Extract prose paragraphs & list bullets for contrast checks (<= 2/para, <= 1/sentence)
        # 1) Check each \item inside itemize/enumerate environments individually
        for list_m in re.finditer(
            r"\\begin\{(itemize|enumerate)\*?\}(?:\[[^\]]*\])?(.*?)\\end\{\1\*?\}",
            txt,
            flags=re.DOTALL,
        ):
            list_start_line = txt[: list_m.start()].count("\n") + 1
            list_body = list_m.group(2)
            item_matches = list(re.finditer(r"\\item\b", list_body))
            for i_idx, im in enumerate(item_matches, 1):
                item_end = item_matches[i_idx].start() if i_idx < len(item_matches) else len(list_body)
                item_txt = list_body[im.end() : item_end].strip()
                item_line = list_start_line + list_body[: im.start()].count("\n")
                item_contrasts = find_contrasts_in_prose(item_txt)
                if len(item_contrasts) > MAX_PARA_CONTRASTS:
                    issues.append(
                        f"[CONTRAST] {p.name}:{item_line} item #{i_idx}: "
                        f"{len(item_contrasts)} contrast transitions ({item_contrasts})"
                    )
                for s_idx, sent in enumerate(split_sentences(item_txt), 1):
                    sc = find_contrasts_in_prose(sent)
                    if len(sc) > MAX_SENT_CONTRASTS:
                        snip = sent[:110] + ("..." if len(sent) > 110 else "")
                        issues.append(
                            f"[CONTRAST-SENT] {p.name}:{item_line} item #{i_idx} sent #{s_idx}: "
                            f"{len(sc)} contrast transitions ({sc}) in '{snip}'"
                        )

        # 2) Check all prose paragraphs (ignoring figure/table/algorithm/itemize/enumerate environments)
        prose_txt = re.sub(
            r"\\begin\{(figure|table|algorithm|itemize|enumerate)\*?\}.*?\\end\{\1\*?\}",
            _blank_preserve_newlines,
            txt,
            flags=re.DOTALL,
        )
        prose_txt = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}|\\ifshowaidisclosure|\\fi", "", prose_txt)
        cur_lines: List[str] = []
        cur_start: Optional[int] = None
        para_blocks: List[Tuple[int, str]] = []
        for lineno, line in enumerate(prose_txt.splitlines(), 1):
            if line.strip() == "":
                if cur_lines and cur_start is not None:
                    para_blocks.append((cur_start, "\n".join(cur_lines)))
                    cur_lines = []
                    cur_start = None
            else:
                if cur_start is None:
                    cur_start = lineno
                cur_lines.append(line)
        if cur_lines and cur_start is not None:
            para_blocks.append((cur_start, "\n".join(cur_lines)))

        p_idx = 0
        b_i = 0
        while b_i < len(para_blocks):
            p_line, blk = para_blocks[b_i]
            s_blk = blk.strip()
            lines_ne = [ln.strip() for ln in s_blk.splitlines() if ln.strip()]
            if all(re.match(r"^\\(?:section|subsection|subsubsection|label)\b", ln) for ln in lines_ne):
                b_i += 1
                continue
            if re.fullmatch(r"\\paragraph\{[^{}]*\}", s_blk) and b_i + 1 < len(para_blocks):
                blk = blk + "\n" + para_blocks[b_i + 1][1]
                b_i += 1
            ins_body = _extract_insightbox_body(blk)
            if ins_body is not None:
                check_blk = ins_body
            else:
                body_lns = [
                    ln for ln in blk.splitlines()
                    if not re.match(r"^\s*\\(?:section|subsection|subsubsection|label)\b", ln)
                ]
                check_blk = "\n".join(body_lns).strip()
            if not check_blk:
                b_i += 1
                continue
            check_no_eq = re.sub(
                r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}",
                " ",
                check_blk,
                flags=re.DOTALL,
            ).strip()
            if not check_no_eq:
                b_i += 1
                continue

            p_idx += 1
            contrasts = find_contrasts_in_prose(check_no_eq)
            if len(contrasts) > MAX_PARA_CONTRASTS:
                issues.append(
                    f"[CONTRAST] {p.name}:{p_line} para #{p_idx}: "
                    f"{len(contrasts)} contrast transitions ({contrasts})"
                )
            for s_idx, sent in enumerate(split_sentences(check_blk), 1):
                sc = find_contrasts_in_prose(sent)
                if len(sc) > MAX_SENT_CONTRASTS:
                    snip = sent[:110] + ("..." if len(sent) > 110 else "")
                    issues.append(
                        f"[CONTRAST-SENT] {p.name}:{p_line} para #{p_idx} sent #{s_idx}: "
                        f"{len(sc)} contrast transitions ({sc}) in '{snip}'"
                    )
            b_i += 1

    # Check ref.bib for zero arXiv preprints
    if REF_BIB.exists():
        bib_txt = REF_BIB.read_text(errors="ignore")
        for m in ARXIV_RE.finditer(bib_txt):
            lineno = bib_txt[: m.start()].count("\n") + 1
            issues.append(f"[ARXIV-BIB] ref.bib:{lineno}: forbidden arXiv string '{m.group(0)}'")

    # Check HOTCRP_ABSTRACT.md parity, banned words, arXiv/legacy metric leaks, and single-sentence contrast limit
    if HOTCRP_MD.exists():
        h_raw = HOTCRP_MD.read_text(errors="ignore")
        for m in ARXIV_RE.finditer(h_raw):
            issues.append(f"[ARXIV-HOTCRP] HOTCRP_ABSTRACT.md: forbidden arXiv reference '{m.group(0)}'")
        for m in LEGACY_METRIC_RE.finditer(h_raw):
            snippet = m.group(0).replace("\n", " ")
            issues.append(f"[LEGACY-METRIC-HOTCRP] HOTCRP_ABSTRACT.md: forbidden legacy metric term '{snippet}'")
        h_lines = h_raw.splitlines()
        h_body = re.sub(r"\s+", " ", " ".join(l.strip() for l in h_lines[6:] if l.strip())).strip()
        for pat in BANNED_WORDS:
            for m in re.finditer(pat, h_body, flags=re.IGNORECASE):
                issues.append(f"[BANNED-HOTCRP] HOTCRP_ABSTRACT.md matched '{m.group(0)}'")
        for s_idx, sent in enumerate(split_sentences(h_body), 1):
            sc = find_contrasts_in_prose(sent)
            if len(sc) > MAX_SENT_CONTRASTS:
                snip = sent[:110] + ("..." if len(sent) > 110 else "")
                issues.append(
                    f"[CONTRAST-SENT] HOTCRP_ABSTRACT.md sent #{s_idx}: "
                    f"{len(sc)} contrast transitions ({sc}) in '{snip}'"
                )
        macros = load_ssot_macros()
        t_body = expand_abstract_tex((BODY_DIR / "00-abstract.tex").read_text(errors="ignore"), macros)
        if h_body != t_body:
            issues.append("[HOTCRP-PARITY] HOTCRP_ABSTRACT.md diverges from body/00-abstract.tex")

    return issues


def _expand_tex_for_alignment(s: str, macros: Optional[Dict[str, str]] = None) -> str:
    s = re.sub(
        r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}",
        " ",
        s,
        flags=re.DOTALL,
    )
    s = re.sub(r"\\(?:label|cite|ref|eqref)\{[^}]*\}", "", s)
    s = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", s)
    effective_macros: Dict[str, str] = {"sysname": _load_sysname()}
    if macros:
        effective_macros.update(macros)
    for k, v in sorted(effective_macros.items(), key=lambda x: -len(x[0])):
        s = re.sub(rf"\\{k}(?:\{{\}}|\b)", v, s)
    s = s.replace(r"\allowbreak", "")
    for _ in range(4):
        s = re.sub(
            r"\\(?:paragraph|textbf|emph|texttt|textrm|mathrm|text|mathbf|boldsymbol|mathcal|mathbb)\{([^{}]*)\}",
            r"\1",
            s,
        )
    s = s.replace("{,}", ",").replace("~", " ").replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_").replace(r"\ ", " ").replace(r"\S", "")
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    s = re.sub(r"[${}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def extract_body_tex_paragraphs(macros: Optional[Dict[str, str]] = None) -> List[dict]:
    """Extract ordered body prose paragraphs from body/01..09 (excluding 00-abstract, floats, lists, insightboxes)."""
    main_tex = (ROOT / "main.tex").read_text(errors="ignore") if (ROOT / "main.tex").exists() else ""
    show_ai = r"\showaidisclosuretrue" in main_tex

    tex_paras: List[dict] = []
    for p in sorted(BODY_DIR.glob("*.tex")):
        if p.name == "00-abstract.tex":
            continue
        raw = strip_comments(p.read_text(errors="ignore"))
        if not show_ai:
            raw = re.sub(r"\\ifshowaidisclosure.*?\\fi", _blank_preserve_newlines, raw, flags=re.DOTALL)
        else:
            raw = re.sub(r"\\ifshowaidisclosure|\\fi", "", raw)
        cleaned = re.sub(
            r"\\begin\{(figure|table|algorithm|itemize|enumerate)\*?\}.*?\\end\{\1\*?\}",
            _blank_preserve_newlines,
            raw,
            flags=re.DOTALL,
        )

        blocks: List[Tuple[int, str]] = []
        cur_lines: List[str] = []
        cur_start: Optional[int] = None
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if line.strip() == "":
                if cur_lines and cur_start is not None:
                    blocks.append((cur_start, "\n".join(cur_lines)))
                    cur_lines = []
                    cur_start = None
            else:
                if cur_start is None:
                    cur_start = lineno
                cur_lines.append(line)
        if cur_lines and cur_start is not None:
            blocks.append((cur_start, "\n".join(cur_lines)))

        pidx = 0
        i = 0
        while i < len(blocks):
            lineno, blk = blocks[i]
            s = blk.strip()
            lines_ne = [ln.strip() for ln in s.splitlines() if ln.strip()]
            if all(re.match(r"^\\(?:section|subsection|subsubsection|label)\b", ln) for ln in lines_ne):
                i += 1
                continue
            if s.startswith(r"\insightbox"):
                i += 1
                continue
            if re.fullmatch(r"\\paragraph\{[^{}]*\}", s) and i + 1 < len(blocks):
                blk = blk + "\n" + blocks[i + 1][1]
                i += 1
            body_lines = [
                ln for ln in blk.splitlines()
                if not re.match(r"^\s*\\(?:section|subsection|subsubsection|label)\b", ln)
            ]
            blk_body = "\n".join(body_lines).strip()
            if not blk_body or blk_body.startswith(r"\insightbox"):
                i += 1
                continue
            blk_no_eq = re.sub(
                r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}",
                "",
                blk_body,
                flags=re.DOTALL,
            ).strip()
            if not blk_no_eq:
                i += 1
                continue
            pidx += 1
            plain = _expand_tex_for_alignment(blk_body, macros)
            tex_paras.append({
                "file": p.name,
                "lineno": lineno,
                "pidx": pidx,
                "plain": plain,
                "has_eq": bool(re.search(r"\\begin\{(?:equation|align|gather|multline)", blk_body)),
            })
            i += 1
    return tex_paras


def _group_pdf_spans(spans: List[dict]) -> List[dict]:
    """Cluster pdftohtml text spans into physical lines, keeping main body spans separate from sub/superscripts."""
    main = sorted([s for s in spans if s["sz"] >= 14], key=lambda s: (s["top"], s["left"]))
    small = sorted([s for s in spans if s["sz"] < 14], key=lambda s: (s["top"], s["left"]))

    lines: List[dict] = []
    for s in main:
        placed = False
        for ln in reversed(lines):
            if abs(s["top"] - ln["y"]) <= 8:
                ln["spans"].append(s)
                rom = [x["top"] for x in ln["spans"] if x["sz"] == 15 and "NimbusRom" in x["fam"]]
                if rom:
                    ln["y"] = sorted(rom)[len(rom) // 2]
                else:
                    ys = sorted(x["top"] for x in ln["spans"])
                    ln["y"] = ys[len(ys) // 2]
                ln["max_sz"] = max(ln["max_sz"], s["sz"])
                placed = True
                break
            if s["top"] - ln["y"] > 12:
                break
        if not placed:
            lines.append({"y": s["top"], "max_sz": s["sz"], "spans": [s]})

    orphan_small: List[dict] = []
    for s in small:
        best = None
        best_d = 999
        for ln in lines:
            dy = s["top"] - ln["y"]
            if -9 <= dy <= 11 and abs(dy) < best_d:
                best = ln
                best_d = abs(dy)
        if best is not None:
            best["spans"].append(s)
        else:
            orphan_small.append(s)

    small_lines: List[dict] = []
    for s in orphan_small:
        placed = False
        for ln in reversed(small_lines):
            if abs(s["top"] - ln["y"]) <= 6:
                ln["spans"].append(s)
                ln["max_sz"] = max(ln["max_sz"], s["sz"])
                placed = True
                break
            if s["top"] - ln["y"] > 10:
                break
        if not placed:
            small_lines.append({"y": s["top"], "max_sz": s["sz"], "spans": [s]})

    out: List[dict] = []
    for ln in lines + small_lines:
        sp = sorted(ln["spans"], key=lambda x: x["left"])
        parts: List[str] = []
        prev_r: Optional[int] = None
        for x in sp:
            if prev_r is not None and x["left"] - prev_r >= 3:
                parts.append(" ")
            parts.append(x["txt"])
            prev_r = max(prev_r or 0, x["right"])
        txt = re.sub(r"\s+", " ", "".join(parts)).strip()
        x0 = min(x["left"] for x in sp)
        x1 = max(x["right"] for x in sp)
        main_sp = [x for x in sp if x["sz"] >= 14] or sp
        first_sp = main_sp[0]
        is_bold = ("Medi" in first_sp["fam"] or "Bold" in first_sp["fam"])
        out.append({
            "y": ln["y"],
            "x0": x0,
            "x1": x1,
            "max_sz": ln["max_sz"],
            "has_body_sz": any(x["sz"] in (15, 17) for x in sp),
            "is_bold": is_bold,
            "text": txt,
            "spans": sp,
        })
    return sorted(out, key=lambda l: l["y"])


def extract_pdf_body_prose_lines(body_pages: int) -> List[dict]:
    """Extract ordered body-prose physical lines from main.pdf via pdftohtml -xml (pages 1..body_pages)."""
    xml_str = subprocess.check_output(
        ["pdftohtml", "-xml", "-i", "-stdout", "-f", "1", "-l", str(body_pages), str(MAIN_PDF)],
        text=True,
        errors="ignore",
    )
    root = ET.fromstring(xml_str)
    fonts: Dict[str, Tuple[int, str]] = {}
    for page in root.findall("page"):
        for f in page.findall("fontspec"):
            fonts[f.attrib["id"]] = (int(f.attrib["size"]), f.attrib["family"])

    pdf_lines: List[dict] = []
    started_body = False
    stopped_refs = False
    for page in root.findall("page"):
        if stopped_refs:
            break
        pno = int(page.attrib["number"])
        pw = int(page.attrib["width"])
        ph = int(page.attrib["height"])
        col_mid = pw / 2.0

        all_spans: List[dict] = []
        for t in page.findall("text"):
            sz, fam = fonts[t.attrib["font"]]
            if "Arial" in fam:
                continue
            txt = "".join(t.itertext())
            if not txt.strip():
                continue
            top = int(t.attrib["top"])
            left = int(t.attrib["left"])
            w = int(t.attrib["width"])
            if top > int(ph * 0.925):  # footer page number
                continue
            all_spans.append({"top": top, "left": left, "right": left + w, "sz": sz, "fam": fam, "txt": txt})

        # Detect double-column top/bottom floats (figure*, table*, title/author)
        full_lines = _group_pdf_spans(all_spans)
        wide_ys = set()
        in_wide_cap = False
        in_wide_tbl = False
        prev_wy: Optional[int] = None
        for ln in full_lines:
            sp = ln["spans"]
            crosses = any(s["left"] < col_mid - 13 and s["right"] > col_mid + 12 for s in sp)
            if not crosses:
                for a, b in zip(sp, sp[1:]):
                    if a["left"] < col_mid - 13 and b["right"] > col_mid + 12 and (b["left"] - a["right"]) <= 22:
                        crosses = True
                        break
            if crosses:
                wide_ys.add(ln["y"])
                prev_wy = ln["y"]
                if re.match(r"^(?:Figure|Table)\s+\d+:", ln["text"]):
                    in_wide_cap = True
                    in_wide_tbl = ln["text"].startswith("Table")
            elif in_wide_cap and prev_wy is not None and (ln["y"] - prev_wy) <= 22 and ln["x0"] < 110 and ln["max_sz"] == 15:
                wide_ys.add(ln["y"])
                prev_wy = ln["y"]
            elif in_wide_tbl and prev_wy is not None and (ln["y"] - prev_wy) <= 45 and ln["max_sz"] <= 12:
                wide_ys.add(ln["y"])
                prev_wy = ln["y"]
            else:
                in_wide_cap = False
                if ln["max_sz"] >= 15:
                    in_wide_tbl = False

        def is_wide_y(y: int) -> bool:
            return any(abs(y - wy) <= 8 for wy in wide_ys)

        col_specs = [
            (1, 0.0, col_mid, 81, 444),
            (2, col_mid, float(pw), 476, 840),
        ]
        for col_idx, cmin, cmax, col_left, col_right in col_specs:
            if stopped_refs:
                break
            col_spans = [
                s for s in all_spans
                if not is_wide_y(s["top"]) and cmin <= (s["left"] + s["right"]) / 2.0 < cmax
            ]
            col_lines = _group_pdf_spans(col_spans)
            tags = ["prose"] * len(col_lines)

            i = 0
            while i < len(col_lines):
                ln = col_lines[i]
                if ln["max_sz"] >= 18:
                    tags[i] = "heading"
                    i += 1
                    continue
                if not ln["has_body_sz"]:
                    tags[i] = "small"
                    i += 1
                    continue
                # Single-column float caption (Figure N:, Table N:, Algorithm N)
                if abs(ln["x0"] - col_left) <= 3 and (
                    re.match(r"^(?:Figure|Table)\s+\d+:", ln["text"])
                    or (ln["is_bold"] and re.match(r"^Algorithm\s+\d+\b", ln["text"]))
                ):
                    tags[i] = "caption"
                    j = i + 1
                    while (
                        j < len(col_lines)
                        and col_lines[j]["has_body_sz"]
                        and col_lines[j]["max_sz"] < 18
                        and (col_lines[j]["y"] - col_lines[j - 1]["y"]) <= 22
                    ):
                        tags[j] = "caption"
                        j += 1
                    i = j
                    continue
                # Framed \insightbox callout
                if (
                    col_left + 3 <= ln["x0"] <= col_left + 9
                    and ln["is_bold"]
                    and re.match(r"^Insight\s+\d+:", ln["text"])
                ):
                    tags[i] = "insight"
                    j = i + 1
                    while (
                        j < len(col_lines)
                        and (col_left + 3 <= col_lines[j]["x0"] <= col_left + 9)
                        and (col_lines[j]["y"] - col_lines[j - 1]["y"]) <= 22
                    ):
                        tags[j] = "insight"
                        j += 1
                    i = j
                    continue
                # itemize / enumerate list items
                is_bullet = ln["text"].startswith("\u2022") or any(s["txt"].strip() == "\u2022" for s in ln["spans"][:2])
                is_enum = bool(re.match(r"^(?:\d+\.|\([a-z0-9]+\))\s", ln["text"])) and (
                    ln["x0"] >= col_left + 10
                    or (
                        i + 1 < len(col_lines)
                        and col_lines[i + 1]["x0"] >= col_left + 10
                        and (col_lines[i + 1]["y"] - ln["y"]) <= 22
                    )
                )
                if is_bullet or is_enum:
                    tags[i] = "item"
                    j = i + 1
                    while (
                        j < len(col_lines)
                        and col_lines[j]["x0"] >= col_left + 10
                        and (col_lines[j]["y"] - col_lines[j - 1]["y"]) <= 22
                    ):
                        if col_lines[j]["text"].startswith("\u2022"):
                            break
                        tags[j] = "item"
                        j += 1
                    i = j
                    continue
                i += 1

            # Tag displayed equations (equation / align / fractions)
            for idx, ln in enumerate(col_lines):
                if tags[idx] != "prose":
                    continue
                ends_eqnum = bool(re.search(r"\(\d+\)\s*$", ln["text"])) and ln["x1"] >= col_right - 12
                prev_dy = (ln["y"] - col_lines[idx - 1]["y"]) if idx > 0 else 999
                next_dy = (col_lines[idx + 1]["y"] - ln["y"]) if idx + 1 < len(col_lines) else 999
                is_unnumbered_eq = (
                    ln["x0"] > col_left + 20
                    and prev_dy >= 24
                    and next_dy >= 24
                    and not re.search(r"\b[a-z]{4,}\s+[a-z]{4,}\b", ln["text"])
                )
                if (ends_eqnum and (ln["x0"] > col_left + 5 or prev_dy >= 24 or next_dy >= 24)) or is_unnumbered_eq:
                    tags[idx] = "eq"
                    k = idx - 1
                    while k >= 0 and tags[k] == "prose":
                        gap_below = col_lines[k + 1]["y"] - col_lines[k]["y"]
                        gap_above = (col_lines[k]["y"] - col_lines[k - 1]["y"]) if k > 0 else 999
                        is_frac_num = (
                            col_lines[k]["x0"] > col_left + 14
                            and (col_lines[k]["x1"] - col_lines[k]["x0"]) < 140
                            and gap_below <= 16
                        )
                        is_align_ln = (
                            col_lines[k]["x0"] > col_left + 5
                            and col_lines[k]["x1"] < col_right - 15
                            and gap_below <= 34
                            and not col_lines[k]["text"].endswith(":")
                            and (gap_above >= 24 or (k > 0 and col_lines[k - 1]["x0"] > col_left + 5))
                        )
                        if is_frac_num or is_align_ln:
                            tags[k] = "eq"
                            k -= 1
                        else:
                            break
                    k = idx + 1
                    while k < len(col_lines) and tags[k] == "prose":
                        gap_above = col_lines[k]["y"] - col_lines[k - 1]["y"]
                        if (
                            col_lines[k]["x0"] > col_left + 14
                            and (col_lines[k]["x1"] - col_lines[k]["x0"]) < 140
                            and gap_above <= 16
                        ):
                            tags[k] = "eq"
                            k += 1
                        else:
                            break

            for idx, ln in enumerate(col_lines):
                if tags[idx] == "heading":
                    if re.match(r"^1\s+Introduction\b", ln["text"]):
                        started_body = True
                    elif started_body and re.match(r"^References\s*$", ln["text"]):
                        stopped_refs = True
                        break
                if not started_body:
                    continue
                if tags[idx] == "prose":
                    ln["page"] = pno
                    ln["col"] = col_idx
                    ln["is_para_start_hint"] = (
                        (col_left + 11 <= ln["x0"] <= col_left + 19)
                        or (idx > 0 and tags[idx - 1] in ("heading", "insight", "item"))
                        or (idx > 0 and tags[idx - 1] == "prose" and (ln["y"] - col_lines[idx - 1]["y"]) >= 26)
                        or (ln["is_bold"] and (idx == 0 or (ln["y"] - col_lines[idx - 1]["y"]) >= 26 or tags[idx - 1] != "prose"))
                    )
                    pdf_lines.append(ln)
    return pdf_lines


def _para_start_match_score(plain_tex: str, pdf_lines: List[dict], idx: int) -> float:
    t_norm = _norm_alnum(plain_tex)[:45]
    joined = ""
    for k in range(idx, min(idx + 3, len(pdf_lines))):
        txt = pdf_lines[k]["text"]
        joined = (joined[:-1] + txt) if joined.endswith("-") else (joined + " " + txt)
    p_norm = _norm_alnum(joined)[:55]
    if not t_norm or not p_norm:
        return 0.0

    n = min(35, len(t_norm))
    if not (t_norm[:6] == p_norm[:6] or (len(t_norm) < 6 and t_norm == p_norm[: len(t_norm)])):
        n10 = min(10, len(t_norm))
        first_m = 0
        j2 = 0
        for ch in t_norm[:n10]:
            pos = p_norm.find(ch, j2, min(len(p_norm), j2 + 3))
            if pos != -1:
                first_m += 1
                j2 = pos + 1
        if first_m / n10 < 0.70:
            return 0.0

    matched = 0
    j = 0
    for ch in t_norm[:n]:
        pos = p_norm.find(ch, j, min(len(p_norm), j + 6))
        if pos != -1:
            matched += 1
            j = pos + 1
    return matched / n


def _join_pdf_snippet(lines: List[dict], max_chars: int = 72) -> str:
    joined = ""
    for ln in lines[:3]:
        t = ln["text"]
        if joined.endswith("-"):
            joined = joined[:-1] + t
        else:
            joined = (joined + " " + t) if joined else t
        if len(joined) >= max_chars:
            break
    joined = re.sub(r"\s+", " ", joined).strip()
    return (joined[:max_chars] + "...") if len(joined) > max_chars else joined


def check_compiled_paragraph_lines(body_pages: int) -> Tuple[List[str], dict]:
    """Measure exact compiled lines of every body prose paragraph (body/01..09) via main.pdf alignment."""
    issues: List[str] = []
    macros = load_ssot_macros()
    tex_paras = extract_body_tex_paragraphs(macros)
    pdf_lines = extract_pdf_body_prose_lines(body_pages)

    stats = {
        "total_paras": len(tex_paras),
        "total_lines": len(pdf_lines),
        "max_lines": 0,
        "over_limit": 0,
    }
    if not tex_paras or not pdf_lines:
        issues.append("[PARA-LINES-SYNC] Could not extract body paragraphs or PDF lines from main.pdf")
        return issues, stats

    starts: List[Tuple[Optional[int], float]] = []
    cur = 0
    for tp in tex_paras:
        best_i: Optional[int] = None
        best_eff = -1.0
        best_sc = 0.0
        for cand in range(cur, min(len(pdf_lines), cur + 80)):
            sc = _para_start_match_score(tp["plain"], pdf_lines, cand)
            if sc < 0.70:
                continue
            hint = 0.05 if pdf_lines[cand]["is_para_start_hint"] else 0.0
            eff = sc + hint - 0.0005 * (cand - cur)
            if eff > best_eff:
                best_eff = eff
                best_sc = sc
                best_i = cand
            if sc >= 0.92 and pdf_lines[cand]["is_para_start_hint"]:
                best_i = cand
                best_sc = sc
                break
        if best_i is None:
            issues.append(
                f"[PARA-LINES-SYNC] Failed to align {tp['file']}:{tp['lineno']} para #{tp['pidx']} "
                f"against main.pdf (is main.pdf out of date? Run 'make pdf'): \"{tp['plain'][:60]}...\""
            )
            return issues, stats
        starts.append((best_i, best_sc))
        cur = best_i + 1

    for pi, tp in enumerate(tex_paras):
        st = starts[pi][0]
        en = starts[pi + 1][0] if pi + 1 < len(tex_paras) else len(pdf_lines)
        assert st is not None and en is not None
        nlines = en - st
        stats["max_lines"] = max(stats["max_lines"], nlines)
        if nlines > MAX_PARA_COMPILED_LINES:
            stats["over_limit"] += 1
            p_start = f"p.{pdf_lines[st]['page']}C{pdf_lines[st]['col']}"
            p_end = f"p.{pdf_lines[en - 1]['page']}C{pdf_lines[en - 1]['col']}"
            loc_str = p_start if p_start == p_end else f"{p_start}..{p_end}"
            snip = _join_pdf_snippet(pdf_lines[st:en])
            issues.append(
                f"[PARA-LINES] {tp['file']}:{tp['lineno']} para #{tp['pidx']}: "
                f"{nlines} compiled lines (limit <= {MAX_PARA_COMPILED_LINES}; {loc_str}): \"{snip}\""
            )

    return issues, stats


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
    for m in ARXIV_RE.finditer(pdf_txt):
        ctx = pdf_txt[max(0, m.start() - 25):m.end() + 25].replace("\n", " ")
        issues.append(f"[ARXIV-PDF] Compiled PDF contains '{m.group(0)}' in '...{ctx}...'")
    for m in LEGACY_METRIC_RE.finditer(pdf_txt):
        ctx = pdf_txt[max(0, m.start() - 25):m.end() + 25].replace("\n", " ")
        issues.append(f"[LEGACY-METRIC-PDF] Compiled PDF contains '{m.group(0).replace(chr(10), ' ')}' in '...{ctx}...'")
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

    # Check compiled body paragraph line limit (<= 15 compiled lines per body prose paragraph, excl. abstract)
    para_line_issues, para_stats = check_compiled_paragraph_lines(body_pages)
    issues.extend(para_line_issues)
    info["para_stats"] = para_stats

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


def _discover_latex_figures() -> List[dict]:
    """Scan main.tex and body/*.tex (comments stripped) for all \\includegraphics targets."""
    tex_paths: List[Path] = []
    main_tex = ROOT / "main.tex"
    if main_tex.exists():
        tex_paths.append(main_tex)
    tex_paths.extend(sorted(BODY_DIR.glob("*.tex")))

    discovered: List[dict] = []
    seen_paths: set = set()
    for p in tex_paths:
        txt = strip_comments(p.read_text(errors="ignore"))
        for m in INCLUDEGRAPHICS_RE.finditer(txt):
            lineno = txt[: m.start()].count("\n") + 1
            opts = (m.group(1) or "").strip()
            raw_target = m.group(2).strip()
            norm = Path(os.path.normpath(raw_target.replace("\\", "/"))).as_posix()
            suffix = Path(norm).suffix.lower()

            if r"\textwidth" in opts:
                inferred_span = "double"
            elif r"\columnwidth" in opts:
                inferred_span = "single"
            elif r"\linewidth" in opts:
                prev_figs = list(re.finditer(r"\\begin\{(figure\*?)\}", txt[: m.start()]))
                inferred_span = "double" if (prev_figs and prev_figs[-1].group(1) == "figure*") else "single"
            else:
                inferred_span = "single"

            format_error: Optional[str] = None
            if suffix in RASTER_EXTS:
                rel_path = norm
                format_error = (
                    f"[FIG-FORMAT] {p.name}:{lineno}: raster image '{norm}' included directly in LaTeX "
                    f"(export vector .pdf instead)"
                )
            elif suffix == "":
                rel_path = f"{norm}.pdf"
            elif suffix != ".pdf":
                rel_path = norm
                format_error = (
                    f"[FIG-FORMAT] {p.name}:{lineno}: figure '{norm}' has unsupported format '{suffix}' "
                    f"(must be vector .pdf)"
                )
            else:
                rel_path = norm

            if rel_path in seen_paths:
                continue
            seen_paths.add(rel_path)
            discovered.append({
                "rel_path": rel_path,
                "src_ref": f"{p.name}:{lineno}",
                "opts": opts,
                "inferred_span": inferred_span,
                "format_error": format_error,
            })
    return discovered


def _parse_pdfinfo(pdf_path: Path) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    proc = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return None, err
    meta: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            meta[key.strip()] = val.strip()
    return meta, None


def _parse_pdffonts(pdf_path: Path) -> Tuple[Optional[List[dict]], Optional[str]]:
    proc = subprocess.run(
        ["pdffonts", str(pdf_path)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return None, err

    lines = proc.stdout.splitlines()
    dash_idx: Optional[int] = None
    for idx, ln in enumerate(lines):
        if "---" in ln and re.fullmatch(r"[- ]+", ln):
            dash_idx = idx
            break
    if dash_idx is None:
        return [], None

    spans = [(m.start(), m.end()) for m in re.finditer(r"-+", lines[dash_idx])]
    fonts: List[dict] = []
    for ln in lines[dash_idx + 1 :]:
        if not ln.strip():
            continue
        parsed: Optional[dict] = None
        if len(spans) >= 6:
            fname = ln[spans[0][0] : spans[0][1]].strip()
            ftype = ln[spans[1][0] : spans[1][1]].strip()
            fenc = ln[spans[2][0] : spans[2][1]].strip()
            femb = ln[spans[3][0] : spans[3][1]].strip().lower()
            fsub = ln[spans[4][0] : spans[4][1]].strip().lower()
            funi = ln[spans[5][0] : spans[5][1]].strip().lower()
            if femb in ("yes", "no") and fsub in ("yes", "no") and funi in ("yes", "no") and ftype:
                parsed = {"name": fname, "type": ftype, "encoding": fenc, "emb": femb, "sub": fsub, "uni": funi}
        if parsed is None:
            m = _PDFFONTS_TAIL_RE.match(ln)
            if m:
                parsed = {
                    "name": m.group("name").strip(),
                    "type": m.group("type").strip(),
                    "encoding": m.group("enc").strip(),
                    "emb": m.group("emb").lower(),
                    "sub": m.group("sub").lower(),
                    "uni": m.group("uni").lower(),
                }
        if parsed is None:
            toks = ln.split()
            for idx_emb in (len(toks) - 5, len(toks) - 4):
                if (
                    idx_emb >= 3
                    and toks[idx_emb].lower() in ("yes", "no")
                    and toks[idx_emb + 1].lower() in ("yes", "no")
                    and toks[idx_emb + 2].lower() in ("yes", "no")
                ):
                    parsed = {
                        "name": toks[0],
                        "type": " ".join(toks[1 : idx_emb - 1]),
                        "encoding": toks[idx_emb - 1],
                        "emb": toks[idx_emb].lower(),
                        "sub": toks[idx_emb + 1].lower(),
                        "uni": toks[idx_emb + 2].lower(),
                    }
                    break
        if parsed is not None:
            fonts.append(parsed)
    return fonts, None


def _parse_pdfimages(pdf_path: Path) -> Tuple[Optional[List[dict]], Optional[str]]:
    proc = subprocess.run(
        ["pdfimages", "-list", str(pdf_path)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return None, err

    lines = proc.stdout.splitlines()
    dash_idx: Optional[int] = None
    for idx, ln in enumerate(lines):
        if "---" in ln and re.fullmatch(r"[- ]+", ln.strip()):
            dash_idx = idx
            break
    if dash_idx is None:
        return [], None

    images: List[dict] = []
    for ln in lines[dash_idx + 1 :]:
        if not ln.strip():
            continue
        toks = ln.split()
        if len(toks) < 12:
            continue
        if toks[2].lower() != "image":
            continue
        try:
            x_ppi: Optional[float] = float(toks[-4])
        except ValueError:
            x_ppi = None
        try:
            y_ppi: Optional[float] = float(toks[-3])
        except ValueError:
            y_ppi = None
        images.append({
            "page": toks[0],
            "num": toks[1],
            "type": toks[2].lower(),
            "width": toks[3],
            "height": toks[4],
            "x_ppi": x_ppi,
            "y_ppi": y_ppi,
        })
    return images, None


def _check_vsdx_source(src_path: Path, rel_src: str) -> List[str]:
    errs: List[str] = []
    if src_path.stat().st_size == 0:
        errs.append(f"[FIG-VSDX-EDITABLE] {rel_src}: Visio source file is empty (0 bytes)")
        return errs
    if not zipfile.is_zipfile(src_path):
        errs.append(f"[FIG-VSDX-EDITABLE] {rel_src}: not a valid ZIP/.vsdx archive")
        return errs
    try:
        with zipfile.ZipFile(src_path, "r") as zf:
            entries = [(name, name.replace("\\", "/").lower()) for name in zf.namelist()]
            has_page_xml = any(
                re.fullmatch(r"visio/pages/page(?!s\.xml$)[^/]*\.xml", low) for _, low in entries
            )
            if not has_page_xml:
                errs.append(
                    f"[FIG-VSDX-EDITABLE] {rel_src}: missing visio/pages/page*.xml inside .vsdx archive"
                )
            embedded_bitmaps = [
                orig
                for orig, low in entries
                if low.startswith("visio/media/") and Path(low).suffix in RASTER_EXTS
            ]
            if embedded_bitmaps:
                errs.append(
                    f"[FIG-VSDX-EDITABLE] {rel_src}: embedded bitmap found inside Visio source "
                    f"({', '.join(embedded_bitmaps[:5])}); redraw as editable native Visio shapes"
                )
            core_entry = next((orig for orig, low in entries if low == "docprops/core.xml"), None)
            if core_entry is not None:
                try:
                    core_root = ET.fromstring(zf.read(core_entry))
                except ET.ParseError as exc:
                    errs.append(f"[FIG-VSDX-EDITABLE] {rel_src}: malformed docProps/core.xml ({exc})")
                else:
                    for elem in core_root.iter():
                        local = elem.tag.rsplit("}", 1)[-1]
                        if local in ("creator", "lastModifiedBy"):
                            val = (elem.text or "").strip()
                            if val and val.lower() not in ("anonymous", "none"):
                                errs.append(
                                    f"[FIG-SRC-ANON] {rel_src}: docProps/core.xml <{local}> leaks '{val}' "
                                    f"(clear personal info via Visio Document Inspector)"
                                )
    except (zipfile.BadZipFile, OSError) as exc:
        errs.append(f"[FIG-VSDX-EDITABLE] {rel_src}: unreadable .vsdx archive ({exc})")
    return errs


def _check_opju_source(src_path: Path, rel_src: str) -> List[str]:
    if src_path.stat().st_size == 0:
        return [f"[FIG-OPJU-INVALID] {rel_src}: Origin source file is empty (0 bytes)"]
    if not zipfile.is_zipfile(src_path):
        return [f"[FIG-OPJU-INVALID] {rel_src}: not a valid Origin .opju ZIP archive"]
    try:
        with zipfile.ZipFile(src_path, "r") as zf:
            if not zf.namelist():
                return [f"[FIG-OPJU-INVALID] {rel_src}: Origin .opju ZIP archive contains no entries"]
    except (zipfile.BadZipFile, OSError) as exc:
        return [f"[FIG-OPJU-INVALID] {rel_src}: unreadable Origin .opju ZIP archive ({exc})"]
    return []


def _load_origin_checksums() -> Dict[str, dict]:
    if not ORIGIN_CHECKSUMS_JSON.exists():
        return {}
    try:
        data = json.loads(ORIGIN_CHECKSUMS_JSON.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(data, dict):
        if isinstance(data.get("figures"), dict):
            return data["figures"]
        return data
    return {}


def _compute_origin_bundle_sha256(stem: str) -> Optional[str]:
    data_dir = ORIGIN_DATA_DIR / stem
    if not data_dir.is_dir():
        return None
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        return None
    files: Dict[str, str] = {}
    for cp in csv_files:
        files[cp.name] = hashlib.sha256(cp.read_bytes()).hexdigest()
    manifest = "".join(f"{name}:{h}\n" for name, h in sorted(files.items()))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def check_figures(strict_figures: bool = False) -> Tuple[List[str], List[str], dict]:
    """Deep QA for all referenced paper figures: fonts, anonymity, widths, vector/DPI, and Origin/Visio sources."""
    errors: List[str] = []
    warnings: List[str] = []
    stats: dict = {
        "total_figs": 0,
        "pdfs_valid": 0,
        "type3_count": 0,
        "unembedded_count": 0,
        "anon_leaks": 0,
        "illegal_rasters": 0,
        "width_errors": 0,
        "origin_total": 0,
        "origin_locked": 0,
        "origin_draft": 0,
        "visio_total": 0,
        "visio_locked": 0,
        "visio_draft": 0,
        "locked_total": 0,
        "registered_total": 0,
        "draft_figures": [],
        "strict_figures": strict_figures,
    }

    discovered = _discover_latex_figures()
    checksums = _load_origin_checksums()

    for item in discovered:
        rel_path = item["rel_path"]
        src_ref = item["src_ref"]
        stats["total_figs"] += 1

        if item["format_error"]:
            errors.append(item["format_error"])
            if Path(rel_path).suffix.lower() in RASTER_EXTS:
                stats["illegal_rasters"] += 1
            continue

        reg_entry = FIGURE_REGISTRY.get(rel_path)
        if reg_entry is not None:
            kind: Optional[str] = reg_entry["kind"]
            span = reg_entry["span"]
            stats["registered_total"] += 1
            if kind == "origin":
                stats["origin_total"] += 1
            elif kind == "visio":
                stats["visio_total"] += 1
        else:
            kind = None
            span = item["inferred_span"]
            reg_msg = (
                f"[FIG-REGISTRY] {rel_path} (from {src_ref}, inferred span={span}): "
                f"not registered in FIGURE_REGISTRY; classify explicitly as Origin (.opju) or Visio (.vsdx)"
            )
            if strict_figures:
                errors.append(reg_msg)
            else:
                warnings.append(reg_msg)

        pdf_path = ROOT / rel_path
        pdf_ok = True

        # 1. Existence check
        if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
            errors.append(f"[FIG-MISSING] {rel_path}: referenced in {src_ref} but PDF is missing or empty")
            continue

        # 2. Fonts (pdffonts) — HARD in both modes
        fonts, font_err = _parse_pdffonts(pdf_path)
        if font_err is not None or fonts is None:
            errors.append(f"[FIG-PDF-ERROR] {rel_path}: pdffonts failed ({font_err})")
            pdf_ok = False
        else:
            for f in fonts:
                if re.search(r"\btype\s*3\b", f["type"], re.IGNORECASE):
                    errors.append(
                        f"[FIG-TYPE3] {rel_path}: contains bitmap Type 3 font '{f['name']}' (type='{f['type']}')"
                    )
                    stats["type3_count"] += 1
                    pdf_ok = False
                if f["emb"] != "yes":
                    errors.append(
                        f"[FIG-FONT-UNEMBEDDED] {rel_path}: unembedded font '{f['name']}' "
                        f"(type='{f['type']}', emb='{f['emb']}')"
                    )
                    stats["unembedded_count"] += 1
                    pdf_ok = False

        # 3 & 4. Metadata anonymity & Physical page width (pdfinfo) — HARD in both modes
        meta, info_err = _parse_pdfinfo(pdf_path)
        if info_err is not None or meta is None:
            errors.append(f"[FIG-PDF-ERROR] {rel_path}: pdfinfo failed ({info_err})")
            pdf_ok = False
            meta = {}
        else:
            author = meta.get("Author", "").strip()
            if author and author.lower() not in ("anonymous", "none"):
                errors.append(
                    f"[FIG-ANON] {rel_path}: PDF Author metadata leaks '{author}' (strip Author before export)"
                )
                stats["anon_leaks"] += 1
                pdf_ok = False
            for field in ("Title", "Subject", "Keywords", "Creator", "Producer"):
                val = meta.get(field, "").strip()
                if val and (FIG_META_LEAK_RE.search(val) or LEAK_RE.search(val)):
                    errors.append(f"[FIG-ANON] {rel_path}: PDF {field} metadata leaks local path/identity '{val}'")
                    stats["anon_leaks"] += 1
                    pdf_ok = False

            psize = meta.get("Page size", "")
            m_sz = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*x\s*([0-9]+(?:\.[0-9]+)?)\s*pts", psize)
            if not m_sz:
                errors.append(f"[FIG-WIDTH] {rel_path}: could not parse PDF Page size '{psize}'")
                stats["width_errors"] += 1
                pdf_ok = False
            else:
                w_pt = float(m_sz.group(1))
                h_pt = float(m_sz.group(2))
                try:
                    rot = int(meta.get("Page rot", "0")) % 360
                except ValueError:
                    rot = 0
                if rot in (90, 270):
                    w_pt, h_pt = h_pt, w_pt
                lo, hi = FIG_WIDTH_BOUNDS[span]
                if not (lo <= w_pt <= hi):
                    errors.append(
                        f"[FIG-WIDTH] {rel_path}: page width {w_pt:.2f} pt outside {span}-column bounds "
                        f"[{lo:.0f}, {hi:.0f}] pt"
                    )
                    stats["width_errors"] += 1
                    pdf_ok = False

        # 5. Vector / Raster Image Check (pdfimages -list) — HARD in both modes
        images, img_err = _parse_pdfimages(pdf_path)
        if img_err is not None or images is None:
            errors.append(f"[FIG-PDF-ERROR] {rel_path}: pdfimages failed ({img_err})")
            pdf_ok = False
        else:
            basename = pdf_path.name
            if basename not in RASTER_WHITELIST:
                if images:
                    errors.append(
                        f"[FIG-RASTER] {rel_path}: contains {len(images)} embedded raster image(s) "
                        f"(must be pure vector; no pasted PNG/screenshot inside Origin or Visio)"
                    )
                    stats["illegal_rasters"] += 1
                    pdf_ok = False
            elif images:
                low_dpi_rows = []
                min_seen: Optional[float] = None
                for row in images:
                    xp, yp = row["x_ppi"], row["y_ppi"]
                    if xp is None or yp is None:
                        low_dpi_rows.append(f"#{row['num']} {row['width']}x{row['height']} @ unknown ppi")
                    else:
                        row_min = min(xp, yp)
                        if row_min < MIN_WHITELIST_RASTER_DPI:
                            min_seen = row_min if min_seen is None else min(min_seen, row_min)
                            low_dpi_rows.append(
                                f"#{row['num']} {row['width']}x{row['height']} @ {xp:g}x{yp:g} ppi"
                            )
                if low_dpi_rows:
                    min_desc = f"{min_seen:g} ppi" if min_seen is not None else "unknown ppi"
                    errors.append(
                        f"[FIG-RASTER-DPI] {rel_path}: {len(low_dpi_rows)}/{len(images)} whitelisted raster "
                        f"image(s) below {MIN_WHITELIST_RASTER_DPI:g} ppi (min {min_desc}: "
                        f"{', '.join(low_dpi_rows[:4])})"
                    )
                    stats["illegal_rasters"] += 1
                    pdf_ok = False

        if pdf_ok:
            stats["pdfs_valid"] += 1

        # 6. Origin (.opju) / Visio (.vsdx) Source Pairing & Export Authenticity
        if kind is None:
            continue

        stem = pdf_path.stem
        parent = pdf_path.parent
        creator = meta.get("Creator", "")
        producer = meta.get("Producer", "")
        creator_producer = f"{creator} {producer}".strip()
        is_script_pdf = bool(SCRIPT_GEN_RE.search(creator_producer))

        if kind == "origin":
            pref_path = parent / f"{stem}.opju"
            legacy_path = parent / f"{stem}.opj"
            tool_label = "Origin"
            pref_ext = ".opju"
        else:
            pref_path = parent / f"{stem}.vsdx"
            legacy_path = parent / f"{stem}.vsd"
            tool_label = "Visio"
            pref_ext = ".vsdx"

        rel_pref = pref_path.relative_to(ROOT).as_posix()
        src_path: Optional[Path] = None
        if pref_path.exists():
            src_path = pref_path
        elif legacy_path.exists():
            src_path = legacy_path
            rel_legacy = legacy_path.relative_to(ROOT).as_posix()
            warnings.append(
                f"[FIG-LEGACY-SRC] {rel_legacy}: legacy {tool_label} format detected; "
                f"re-save as '{rel_pref}' ({pref_ext})"
            )

        if src_path is not None:
            # Case A — Source EXISTS (LOCKED figure)
            rel_src = src_path.relative_to(ROOT).as_posix()
            stats["locked_total"] += 1
            if kind == "origin":
                stats["origin_locked"] += 1
            else:
                stats["visio_locked"] += 1

            # Creator/Producer authenticity (HARD in both modes)
            if is_script_pdf:
                errors.append(
                    f"[FIG-CREATOR] {rel_path}: co-located source '{rel_src}' exists, but PDF was still "
                    f"generated by script/draft tool (Creator='{creator}', Producer='{producer}') "
                    f"instead of exported from {tool_label}"
                )
            elif kind == "origin" and re.search(r"\bvisio\b", creator_producer, re.IGNORECASE):
                errors.append(
                    f"[FIG-CREATOR] {rel_path}: registered as Origin data figure, but PDF Creator/Producer "
                    f"indicates Visio (Creator='{creator}', Producer='{producer}')"
                )
            elif kind == "visio" and re.search(r"\borigin(?:pro|lab)?\b", creator_producer, re.IGNORECASE):
                errors.append(
                    f"[FIG-CREATOR] {rel_path}: registered as Visio schematic figure, but PDF Creator/Producer "
                    f"indicates Origin (Creator='{creator}', Producer='{producer}')"
                )

            # Source container editability & anonymity checks (HARD in both modes)
            if src_path.suffix.lower() == ".vsdx":
                errors.extend(_check_vsdx_source(src_path, rel_src))
            elif src_path.suffix.lower() == ".opju":
                errors.extend(_check_opju_source(src_path, rel_src))
            elif src_path.stat().st_size == 0:
                code = "[FIG-OPJU-INVALID]" if kind == "origin" else "[FIG-VSDX-EDITABLE]"
                errors.append(f"{code} {rel_src}: source file is empty (0 bytes)")

            # Content-Hash Data Drift check for Origin figures via origin_data/checksums.json
            if kind == "origin":
                cs_entry = checksums.get(stem) or checksums.get(rel_path)
                if isinstance(cs_entry, dict):
                    locked_sha = (cs_entry.get("locked_bundle_sha256") or "").strip()
                    recorded_sha = (cs_entry.get("bundle_sha256") or "").strip()
                    live_sha = _compute_origin_bundle_sha256(stem)
                    drift_sha: Optional[str] = None
                    if locked_sha:
                        if live_sha is not None and live_sha != locked_sha:
                            drift_sha = live_sha
                        elif recorded_sha and recorded_sha != locked_sha:
                            drift_sha = recorded_sha
                    if drift_sha is not None:
                        drift_msg = (
                            f"[FIG-DATA-DRIFT] {rel_path}: Origin CSV bundle hash changed "
                            f"(locked={locked_sha[:12]}..., current={drift_sha[:12]}...); "
                            f"re-import CSVs in Origin and re-export PDF"
                        )
                        if strict_figures:
                            errors.append(drift_msg)
                        else:
                            warnings.append(drift_msg)

            # Filesystem mtime freshness check (WARNING ONLY — never hard error)
            pdf_mtime = pdf_path.stat().st_mtime
            src_mtime = src_path.stat().st_mtime
            if pdf_mtime + 2.0 < src_mtime:
                warnings.append(
                    f"[FIG-MTIME-WARN] {rel_path}: PDF mtime is older than '{rel_src}' "
                    f"(verify PDF re-export if source was just edited; ignore on fresh git clone)"
                )
            if kind == "origin":
                csv_dir = ORIGIN_DATA_DIR / stem
                if csv_dir.is_dir():
                    newer_csvs = [
                        cp.name
                        for cp in sorted(csv_dir.glob("*.csv"))
                        if cp.stat().st_mtime > pdf_mtime + 2.0
                    ]
                    if newer_csvs:
                        warnings.append(
                            f"[FIG-MTIME-WARN] {rel_path}: Origin CSV data ({', '.join(newer_csvs[:4])}) "
                            f"has newer mtime than PDF (verify re-import/export; ignore on fresh git clone)"
                        )
        else:
            # Case B — Source DOES NOT EXIST (DRAFT figure)
            stats["draft_figures"].append({"rel_path": rel_path, "kind": kind, "expected_src": rel_pref})
            if kind == "origin":
                stats["origin_draft"] += 1
            else:
                stats["visio_draft"] += 1

            if strict_figures:
                errors.append(
                    f"[FIG-SOURCE-MISSING] {rel_path}: missing required co-located {tool_label} source '{rel_pref}'"
                )
                if is_script_pdf:
                    errors.append(
                        f"[FIG-CREATOR] {rel_path}: PDF is still a script/Matplotlib draft "
                        f"(Creator='{creator}', Producer='{producer}') instead of exported from {tool_label}"
                    )

    return errors, warnings, stats


def main():
    parser = argparse.ArgumentParser(
        description="OSDI '27 Paper Quality, Page-Budget, Figure QA, De-AI-fication & Anonymity Linter."
    )
    parser.add_argument(
        "--strict-figures",
        action="store_true",
        default=False,
        help="Require locked Origin (.opju) and Visio (.vsdx) sources, authentic exports, and zero data drift.",
    )
    args = parser.parse_args()

    issues = lint_tex_and_hotcrp()
    num_density = compute_numeric_density()
    pdf_issues, info = check_pdf_and_log()
    issues.extend(pdf_issues)
    fig_errors, fig_warnings, fig_stats = check_figures(strict_figures=args.strict_figures)
    issues.extend(fig_errors)

    print(f"Total PDF pages : {info.get('total_pages')}")
    print(f"Main body pages : {info.get('body_pages')} (OSDI limit <= 12, References start: p.{info.get('ref_page')})")
    ps = info.get("para_stats")
    if ps:
        print(
            f"Body paragraphs : {ps['total_paras']} prose paras / {ps['total_lines']} compiled lines "
            f"(max {ps['max_lines']} lines, limit <= {MAX_PARA_COMPILED_LINES}; {ps['over_limit']} over limit)"
        )
    if num_density["total_words"] > 0:
        print(
            f"Numeric density : {num_density['overall_per_100w']:.1f} nums/100w overall "
            f"(max {num_density['max_per_100w']:.1f} in {num_density['max_file']}; target ~10-12)"
        )
    w_status = "widths OK" if fig_stats["width_errors"] == 0 else f"{fig_stats['width_errors']} width err(s)"
    print(
        f"Figure QA       : {fig_stats['pdfs_valid']}/{fig_stats['total_figs']} PDFs valid "
        f"({fig_stats['type3_count']} Type-3, {fig_stats['unembedded_count']} unembedded, "
        f"{fig_stats['anon_leaks']} Author leaks, {fig_stats['illegal_rasters']} illegal rasters, {w_status})"
    )
    if args.strict_figures:
        src_mode = "[mode: STRICT-FINAL]"
    elif fig_stats["draft_figures"]:
        src_mode = "[mode: draft; run 'make check-final' before submission]"
    else:
        src_mode = "[mode: draft]"
    print(
        f"Figure sources  : {fig_stats['locked_total']}/{fig_stats['registered_total']} locked "
        f"({fig_stats['origin_locked']}/{fig_stats['origin_total']} Origin .opju, "
        f"{fig_stats['visio_locked']}/{fig_stats['visio_total']} Visio .vsdx) {src_mode}"
    )
    if info.get("sections"):
        print("Section page starts:")
        for num, title, pno in info["sections"]:
            print(f"  Sec. {num} ({title}): p.{pno}")

    if fig_warnings:
        print(f"\nWarnings ({len(fig_warnings)}):")
        for w in fig_warnings:
            print("  -", w)

    if issues:
        print(f"\nFAILED with {len(issues)} issue(s):")
        for it in issues:
            print("  -", it)
        sys.exit(1)
    else:
        strict_note = ", STRICT Origin/Visio sources OK" if args.strict_figures else ""
        print(
            f"\nALL OSDI '27 CHECKS PASSED (0 errors, 0 Overfull, 0 BibTeX/hyperref warnings, "
            f"0 banned words, 0 arXiv/legacy-metric leaks, 0 comma-space, <= {MAX_PARA_COMPILED_LINES} lines/para, "
            f"<= {MAX_SENT_CONTRASTS} contrast/sent, 0 Type-3/raster/anon fig issues{strict_note}, "
            f"HotCRP parity OK, <= 12 body pages)."
        )


if __name__ == "__main__":
    main()
