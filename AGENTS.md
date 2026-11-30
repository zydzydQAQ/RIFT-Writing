# OSDI 2027 Paper Writing, Typesetting, Figure & Formula Guidelines (`RIFT-Writing/AGENTS.md`)

This document is the single authoritative engineering and writing specification for the **OSDI 2027** submission of **RIFT** (*Energy-Efficient Multi-Tenant LLM Serving via Spatial-Temporal-Frequency Disaggregation*). All agents editing `.tex` files, figure scripts, tables, formulas, or `ref.bib` follow every rule below without exception.

---

## Part 1: Template, Page Limit, Typography & Section Page Budget

### 1.1 Official Conference & Template Configuration (USENIX OSDI 2027)

- **Target Venue**: 21st USENIX Symposium on Operating Systems Design and Implementation (**OSDI '27**, Double-Blind Research Track).
- **Official USENIX LaTeX Style**: `usenix-2020-09.sty` with `\documentclass[letterpaper,twocolumn,10pt]{article}`.
- **Strict Format Rule (Zero Margin, Font, or Spacing Overrides)**:
  - `main.tex` uses `usenix-2020-09.sty` verbatim (`10pt` body / `12pt` leading Times Roman via `mathptmx` + `pslatex`, US Letter `8.5in × 11.0in`, active text area `7.0in × 9.0in`, `0.75in` left/right margins, `1.0in` top/bottom margins, `0.33in` column gutter, `\columnwidth = 3.335in`).
  - Do **not** override margins (`\geometry`, `\textwidth`, `\textheight`, `\topmargin`), line spacing (`\baselinestretch`, `\linespread`), font families (`\familydefault`, `\rmdefault`, `helvet`), or float spacing (`\textfloatsep`, `\dbltextfloatsep`, `\abovecaptionskip`, `\belowcaptionskip`).
  - Do **not** insert negative `\vspace` hacks anywhere in prose, headings, floats, or tables.
  - Double-blind anonymity: `\author{Anonymous OSDI '27 Submission \#XXX}`; zero author names, affiliations, grant numbers, or identifying repository URLs anywhere in text, figures, or metadata.
  - Bibliography style: `\bibliographystyle{plain}` with `\bibliography{ref}` starting on a fresh page via `\clearpage`.

### 1.2 Strict Page Limit

- **Main Body Limit**: **Strictly $\le 12$ pages excluding references** (no appendices). All content from Title and Abstract through Conclusion (Sections 1–7, all figures and tables) fits cleanly within pages 1–12.
- **References**: Unlimited pages, separated from the main body via `\clearpage`.

### 1.3 Page Geometry & Typography Reference (`usenix-2020-09.sty`)

| Layout Element | Exact Specification (`usenix-2020-09.sty`) | Constraint |
| --- | --- | --- |
| **Paper Size** | US Letter (`8.5in × 11.0in`) | Never change to A4 |
| **Text Area** | `7.00in × 9.00in` (`0.75in` sides, `1.00in` top/bottom) | Managed by `usenix-2020-09.sty` |
| **Column Width** | `\columnwidth = 3.335in` (`0.33in` columnsep), `\textwidth = 7.00in` | 1:1 figure canvas target |
| **Body Font & Leading** | `10pt` Times Roman / `12pt` leading (`mathptmx` + `pslatex`) | No font overrides |
| **Paper Title** | `\Large \bf` (`14pt` bold Times Roman) | Single centered title |
| **Section Headings** | `12pt` bold (`\section`), `11pt`/`10pt` bold (`\subsection`) | Native USENIX style |
| **Captions** | Figure & sub-figure captions **below** figure; Table captions **above** table | Zero top sub-figure titles |

### 1.4 Desk-Reject Red Lines (Phase 0 Checks)

1. **Zero format tampering**: No margin, font, baseline, or float-gap modifications; no `\vspace` squeezing.
2. **Strict 12-page main-body ceiling**: `References` begins on or before page 13; main text ends on or before page 12.
3. **Complete double-blind hygiene**: Third-person citations for prior work; zero identifying paths, usernames, or institutional leaks.
4. **Clean compilation**: Zero LaTeX errors, zero undefined references (`??`), zero `Overfull \hbox` warnings.
5. **Complete author lists in `ref.bib`**: Avoid `and others` / truncated `et al.` in BibTeX entries whenever full author lists are practical; follow formal publication metadata discipline (§4.1).

### 1.5 Fixed 8-Block Structure & 12-Page Budget (Abstract + Sections 1–7)

| Section Block (`body/*.tex`) | Target Budget | Visual Anchors & Labels |
| --- | --- | --- |
| **Title + Abstract** (`00-abstract.tex`) | **0.45p** (`Abstract` 0.25p) | Two crisp paragraphs after `\maketitle` |
| **1. Introduction** (`01-introduction.tex`, `\label{sec:intro}`) | **1.35p** | `Figure~\ref{fig:intro_paradigm}` (`figure/01-introduction/fig1_intro_paradigm.pdf`), 4 OSDI'27 contributions |
| **2. Background** (`02-background.tex`, `\label{sec:bg}`) | **0.85p** | 2 clean subsections (`2.1`, `2.2`, zero spoilers for §3/§4), `Figure~\ref{fig:bg_workflow}` (`figure/02-background/fig2_llm_dvfs_background.pdf`), Eq.~\ref{eq:bg_energy} |
| **3. Motivation** (`03-motivation.tex`, `\label{sec:mot}`) | **1.75p** | 4 orthogonal subsections + 4 framed `\insightbox` blocks, `Figure~\ref{fig:mot_coupling}` (`fig3_clock_coupling_power.pdf`), `Figure~\ref{fig:mot_crossover}` (`fig4_crossover_apc.pdf`); zero duplicate tables |
| **4. Design** (`04-design.tex`, `\label{sec:design}`) | **3.10p** | `Figure~\ref{fig:design_arch}`, `Figure~\ref{fig:design_tw}`, `Table~\ref{tab:design_notations}`, core equations & algorithms |
| **5. Evaluation** (`05-evaluation.tex`, `\label{sec:eval}`) | **3.75p** | `Figure~\ref{fig:eval_live_main}`, `Figure~\ref{fig:eval_des_sweep}`, `Figure~\ref{fig:eval_scaleout}`, `Figure~\ref{fig:eval_l2}`, `Table~\ref{tab:eval_profiles}`, `Table~\ref{tab:eval_microbench}` |
| **6. Related Work** (`06-relatedwork.tex`, `\label{sec:related}`) | **0.50p** | Compact thematic comparison across LLM serving, disaggregation, and GPU energy management |
| **7. Conclusion** (`07-conclusion.tex`, `\label{sec:conc}`) | **0.25p** | Concise closing synthesis |
| **Total Main Body (Excl. Refs)** | **$\le 12.00$ pages** | Followed by `\clearpage`, `\bibliographystyle{plain}`, `\bibliography{ref}` |

---

## Part 2: Figure, Plotting & Table Guidelines

### 2.1 Vector PDF Import & Placement Discipline

1. **Vector PDF only**: Import all diagrams and data plots strictly as vector `.pdf` files via `\includegraphics`. Never import `.png` or `.jpg` bitmaps.
2. **1:1 column-width scaling (no `height=...` distortion)**:
   - Single-column figures (`figure[t]`): `\includegraphics[width=\columnwidth]{...}` (source canvas width = **`3.335in`**).
   - Double-column figures (`figure*[t]`): `\includegraphics[width=\textwidth]{...}` (source canvas width = **`7.000in`**).
   - Never force `height=...` to shrink oversized canvases.
3. **No `\vspace` inside floats**: Rely solely on native USENIX float spacing.
4. **Strict bottom placement for all figure & sub-figure captions**: Every `\caption{...}` and every internal sub-figure label (`(a) ...`, `(b) ...`) sits strictly **below** its panel/axis label. Never use top panel titles (`ax.set_title("(a) ...")`). Table captions stay **above** the tabular body.

### 2.2 Canvas Geometry & Optical Arial Typography (Aligned to 10pt Times Roman)

Embed TrueType (Type 42) **Arial** (`ArialMT` / `Arial-BoldMT`, `pdf.fonttype = 42`) across every schematic and data plot. Because sans-serif Arial has a larger x-height than `10pt` Times Roman, standardize figure typography at **`7.5pt–8.0pt` Arial** (strictly `< 10.0pt` body font size; zero math italics inside plots):

| Figure Type | Canvas Width | Recommended Height | Bottom Sub-Captions `(a)/(b)` | Axis Labels, Ticks & Legends | In-Plot Value Labels |
| --- | --- | --- | --- | --- | --- |
| **Single-Column (`figure[t]`)** | **`3.335 in`** | `1.60 – 2.80 in` | **`8.0 pt`** Arial Bold (bottom) | **`7.5 pt`** Arial Regular | **`7.0 pt`** Arial (RIFT Bold) |
| **Double-Column (`figure*[t]`)** | **`7.000 in`** | `1.50 – 2.20 in` | **`8.0 pt`** Arial Bold (bottom) | **`7.5 pt`** Arial Regular | **`7.0 pt`** Arial (RIFT Bold) |

### 2.3 Unified Palette, Accessibility & Source-File Toolchain

1. **Cross-figure palette consistency & grayscale safety (Checkpoint 2.2)**:
   - Use one global color palette across all schematics and evaluation plots; fix each system (`RIFT`, `vLLM`, `DistServe`, `DynamoLLM`, `EcoServe`, `GreenLLM`, `NoDG+DVFS`, `FuDG+DVFS`) to the same color, hatch pattern (`//`, `\\`, `xx`, `..`, solid), and line marker (`o`, `s`, `^`, `D`, `v`) across every figure.
   - Ensure full legibility under color-blind viewing and monochrome laser printing (never rely on luminance-matched red/blue or yellow/light-gray pairs alone). Verify zero overlap between legends, bars, annotations, and curves.
2. **Editable source preservation**:
   - Data plots (`figure/03-motivation/`, `figure/05-evaluation/`): store vector `<name>.pdf` in the chapter directory and keep reproducible plotting sources (`origin/<name>.ogs`, `<name>.opju`, `origin/data/*.csv`, zero legacy `.opj` files).
   - Architecture/workflow diagrams (`figure/01-introduction/`, `figure/02-background/`, `figure/04-design/`): store vector `<name>.pdf` in the chapter directory and keep native vector editable `<name>.vsdx` sources in `visio/` (zero embedded raster bitmaps).

### 2.4 Figure-Table Mutual Exclusivity & Table Formatting

1. **Strict figure-table mutual exclusivity**: Never tabulate experimental data that is already plotted in a figure. Each dataset uses exactly one visual medium (figure *or* table).
   - Retained non-redundant tables: `Table~\ref{tab:design_notations}` (Design notation summary), `Table~\ref{tab:eval_profiles}` (hardware-calibrated model profiles & MAPE validation), and `Table~\ref{tab:eval_microbench}` (system microbenchmarks).
2. **`booktabs` three-line tables**: Use `\toprule`, `\midrule`, `\bottomrule` with zero vertical rules (`|`) and zero `\hline`. Never modify `\arraystretch`. Left-align text columns (`l`) and right-align numeric columns (`r`) with uniform decimal precision (Checkpoint 4.2).
3. **Float ordering (Checkpoint 2.3)**: Place floats `[t]` on the same page as their first citation, or at the top of the immediately following page. Never place a float on a page before its first text reference; maintain strictly increasing figure and table numbering.
4. **Five-element data plot check (Checkpoint 4.1)**: Every data plot verifies (1) bottom caption & sub-captions, (2) non-overlapping legend, (3) unclipped axis ranges encompassing all bars/annotations, (4) x-axis physical quantity and unit, and (5) y-axis physical quantity and unit.

---

## Part 3: Writing, Numerals, Algorithm & Canonical Notation Rules

### 3.1 Prose Logic, Length Limits & Objective Academic Vocabulary (Checkpoints 1.1–1.3)

1. **Three-level logical progression (Checkpoint 1.1)**: Plan section $\to$ paragraph $\to$ sentence structure before writing. Each paragraph fulfills one clear role (topic sentence $\to$ mechanism/evidence $\to$ synthesis). In `§2 Background`, explain core concepts cleanly before system bottlenecks without spoiling `§3` findings or `§4` mechanisms.
2. **Paragraph, sentence, and contrast limits (Checkpoint 1.2)**:
   - Paragraphs: **$\le 25$ compiled lines** (target 8–16 lines).
   - Sentences: **$\le 5$ compiled lines** (target 15–25 words, $\le 1$ subordinate clause).
   - Contrast transitions (`however`, `yet`, `but`, contrastive `while`, `whereas`, `although`, `though`, `still`, `nevertheless`, `nonetheless`, `conversely`, `in contrast`, `on the other hand`): **$\le 2$ per paragraph**.
3. **Forbidden word blacklist (Checkpoint 1.3)**:
   - Subjective assumptions: `obviously`, `clearly`, `naturally`, `easily`, `simply`, `hardly`, `evidently`, `undoubtedly`.
   - Emotional adverbs: `proud`, `proudly`, `happy`, `unfortunately`, `fortunately`, `luckily`, `sadly`, `interestingly`, `surprisingly`, `amazingly`, `shockingly`, `remarkably`.
   - Colloquial/filler phrases: `actually`, `in fact`, `as a matter of fact`, `to be exact`, `notably`, `this means that`, `it is worth noting that`, `needless to say`.
   - Absolutist words: `absolutely`, `definitely`, `totally`, `completely`, `never`, `always`, `must` (replace `must` with `require`, `enforce`, `guarantee`, or `need to`).

### 3.2 Numerals, Units & Identifier Escaping (Checkpoint 2.4)

1. **Consistent decimal precision**: Keep uniform decimal places within each comparison, paragraph, or table column (e.g., `23.8%` vs.\ `14.5%`, not `24%` vs.\ `14.54%`).
2. **Thousands separators & scientific notation**: Insert commas for integer counts $\ge 4$ digits (`1,120`, `2,048`, `12,288`, `44,528`; years like `2027` and standard clock labels like `2520\,MHz` stay compact). Use math-mode scientific notation ($1.5 \times 10^{-3}$), never `1.5e-3`.
3. **Appropriate unit scaling & non-breaking thin space `\,`**: Convert $\ge 1,000\,\mathrm{ms}$ to seconds within a uniform comparison; never mix `1,118\,ms` and `0.30\,s` in the same metric series. Always insert `\,` before units (`48\,GB`, `2520\,MHz`, `150\,ms`, `35.8\,W`). Never use shorthand like `28.6G`.
4. **Underscore escaping**: Always escape underscores outside math mode (`\_`) or prefer hyphenated prose identifiers.

### 3.3 Canonical Single-Letter Notation & Algorithm Rules (Checkpoints 3.1–3.3)

- **Algorithms (Checkpoint 3.1)**: Every `algorithm` block includes explicit **Input**, **Output**, and numbered body lines.
- **Define-before-use & global uniqueness (Checkpoints 3.2–3.3)**: Define every symbol before its first appearance and preserve one unique physical meaning globally across all sections, formulas, figures, and tables:

| Symbol | Unique Global Meaning | Symbol | Unique Global Meaning |
| --- | --- | --- | --- |
| $N$ | Total GPUs in cluster | $g$ | Tensor-parallel (TP) degree |
| $S = N/g$ | Serving instance slots | $n_P, n_D, n_M, n_{L1}$ | Prefill, Decode, Mixed, L1-parked slot counts |
| $f_P, f_D, f_M \in \mathcal{F}$ | Pool SM clock tiers | $c_M$ | Mixed-pool chunk prefill token budget |
| $L, L_u$ | Full prompt & uncached suffix tokens | $K, \hat{K}$ | Actual & estimated output tokens |
| $C = L + K/2$ | Mean active KV context length | $B$ | Active decode batch size |
| $\tau, K_{\min}$ | 2D SeDG prompt & min-output thresholds | $T_{\mathrm{ttft}}, T_{\mathrm{tpot}}$ | Per-tenant TTFT & TPOT SLO targets |
| $\sigma = 0.80$ | Planner SLO safety margin | $\theta = 0.90$ | 1\,Hz Shield activation threshold |
| $P_{\mathrm{idle}}, P_{L1}$ | Active-idle & L1-parked GPU power | $E_{\mathrm{kv}}(L)$ | Cross-GPU KV transfer energy |
| $\Delta P_{\mathrm{tax}}$ | Mixed clock-coupling power tax | $\alpha$ | Mixed prefill-decode interference factor |
| $r$ | Request arrival rate | | |

- **Concise single-line equations**: Keep numbered equations on one line (`\le 0.90\columnwidth`), free of `\underbrace` clutter or implementation tuples.

---

## Part 4: References & 17-Item Pre-Submission Master Checklist

### 4.1 Reference Discipline (Checkpoints 5.1–5.6, `\bibliographystyle{plain}`)

1. **Five complete elements (5.1)**: Every published entry includes full authors, complete title, venue name, year, and page numbers (or article number).
2. **Uniform venue naming (5.2)**: Standardize `booktitle` / `journal` to `"Proceedings of the <Full Venue Name> (<ACRONYM>)"` or `"<Full Journal Name> (<ACRONYM>)"` across all entries in `ref.bib`.
3. **Proper-noun brace protection (5.3)**: Protect acronyms and model/system names with `{...}` (e.g., `{LLM}`, `{GPU}`, `{DVFS}`, `{KV}`, `{PCIe}`, `{NCCL}`, `{FP8}`, `{MoE}`, `{OSDI}`).
4. **Title Case consistency (5.4)**: Capitalize major words and first words after colons; keep interior short function words lowercase.
5. **Full author lists & inline `et al.` hygiene (5.5)**: List complete authors in `ref.bib` (no `and others`); in prose, never attach `et al.` to 1-author or 2-author works (use `Author` or `AuthorA and AuthorB`).
6. **Minimize stale arXiv & cite target venue OSDI (5.6)**: Replace arXiv entries with peer-reviewed versions whenever published; avoid $>2$-year unpublished preprints; cite relevant OSDI systems papers (e.g., Orca~\cite{yu2022orca}, DistServe~\cite{zhong2024distserve}, Sarathi-Serve~\cite{agrawal2024sarathi}, AlpaServe~\cite{li2023alpaserve}, Llumnix~\cite{sun2024llumnix}).

### 4.2 17-Item Pre-Submission Master Checklist

| ID | Category | Verification Rule |
| --- | --- | --- |
| **1.1** | Writing | Section $\to$ paragraph $\to$ sentence logic is crisp; zero filler prose |
| **1.2** | Writing | Paragraphs $\le 25$ lines; sentences $\le 5$ lines ($\le 1$ clause); $\le 2$ contrast transitions/paragraph |
| **1.3** | Writing | Zero forbidden words (`obviously`, `clearly`, `simply`, `notably`, `interestingly`, `must`, `always`, `never`, etc.) |
| **2.1** | Layout | Uniform embedded Arial typography across all 1:1 width figures; all plot text $< 10\,\mathrm{pt}$ |
| **2.2** | Layout | Unified cross-figure palette; color-blind and grayscale-safe patterns/markers |
| **2.3** | Layout | `[t]` placement; floats on same or immediately next page after first citation; monotonic numbering |
| **2.4** | Layout | Uniform decimal precision; commas for $\ge 4$-digit counts; scientific notation; consistent units with `\,` |
| **3.1** | Algorithms | Every `algorithm` block has Input, Output, and numbered body |
| **3.2** | Notation | Every mathematical variable and hyperparameter is defined before first use |
| **3.3** | Notation | Single globally unique physical meaning per symbol (zero collisions) |
| **4.1** | Figures | Every data plot has all 5 elements: bottom title/sub-titles, unoccluded legend, full axis range, X/Y labels + units |
| **4.2** | Tables | Numeric columns right-aligned with aligned decimals; `booktabs` only; zero figure-table duplication |
| **5.1** | Refs | All published references contain authors, title, venue, year, and pages |
| **5.2** | Refs | Uniform `"Full Venue Name (ACRONYM)"` format across `ref.bib` |
| **5.3** | Refs | `{...}` brace protection on all acronyms and proper nouns in titles |
| **5.4** | Refs | Consistent Title Case in `ref.bib` titles |
| **5.5** | Refs | Full author lists in `ref.bib`; correct 1-, 2-, and 3+-author inline citations |
| **5.6** | Refs | Published venues preferred over arXiv; key OSDI literature cited and discussed |
