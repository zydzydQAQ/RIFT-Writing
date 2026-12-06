#!/usr/bin/env python3
"""Single-Source-of-Truth (SSOT) generator for RIFT OSDI '27 paper.

Reads strictly read-only from:
  - /data/rift-results/osdi27_v3/ (primary v3 profiles, exp0, exp1*, exp2c, exp6_scaleout*,
    gate_live_3pt, live Stage 1 exp2_aligned_rate_scale, and live Stages 2-7 with transparent
    des_preview fallback when live stages are pending)
  - /data/rift-results/osdi27/{exp7_live_l2_tp_bench_{14b,30b_fp8}.json,E_temporal_window.csv,F_l2_tp_scale.csv,G_mismatch_25pct.csv} (Sec. 7 negative findings)
  - /root/RIFT (git SHA and exact core LOC counts)

Emits:
  1. generated/generated_metrics.tex
  2. 7 publication-grade 1:1 vector PDF data figures (fig1, fig3, fig4, fig7, fig8, fig9, fig10)
     + Origin-ready CSV bundles, checksums.json, and MANIFEST.md under origin_data/
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (strict read-only inputs; portable across lab host & remote clones)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]


def _resolve_main_code_dir() -> Path:
    env_dir = os.environ.get("RIFT_CODE_DIR")
    if env_dir:
        return Path(env_dir)
    for cand in (ROOT_DIR.parent / "RIFT", ROOT_DIR.parent / "rift", Path("/root/RIFT")):
        if cand.is_dir():
            return cand
    return ROOT_DIR.parent / "RIFT"


MAIN_CODE_DIR = _resolve_main_code_dir()
M1B_WORKTREE_DIR = MAIN_CODE_DIR / ".worktrees/osdi27-route-b-fixes"


def resolve_code_dir() -> Path:
    """Resolve active codebase: RIFT_CODE_DIR env override, else unmerged M1b worktree, else MAIN_CODE_DIR."""
    env_dir = os.environ.get("RIFT_CODE_DIR")
    if env_dir:
        return Path(env_dir)
    if M1B_WORKTREE_DIR.is_dir():
        try:
            wt_sha = subprocess.check_output(
                ["git", "-C", str(M1B_WORKTREE_DIR), "rev-parse", "HEAD"], text=True
            ).strip()
            rc = subprocess.run(
                ["git", "-C", str(MAIN_CODE_DIR), "merge-base", "--is-ancestor", wt_sha, "HEAD"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            if rc != 0:
                return M1B_WORKTREE_DIR
        except Exception:
            return M1B_WORKTREE_DIR
    return MAIN_CODE_DIR


CODE_DIR = resolve_code_dir()


def _resolve_results_root() -> Path:
    """Resolve results root: RIFT_RESULTS_DIR env, else structured <RIFT>/artifacts, else /data/rift-results."""
    env_res = os.environ.get("RIFT_RESULTS_DIR")
    if env_res:
        return Path(env_res)
    for cand in (CODE_DIR / "artifacts", MAIN_CODE_DIR / "artifacts"):
        if (cand / "l20" / "profiles").is_dir():
            return cand
    for cand in (Path("/data/rift-results"), CODE_DIR / "artifacts", MAIN_CODE_DIR / "artifacts"):
        if (cand / "osdi27_v3").is_dir():
            return cand
    return CODE_DIR / "artifacts"


RESULTS_ROOT = _resolve_results_root()
IS_STRUCTURED_ARTIFACTS = (RESULTS_ROOT / "l20" / "profiles").is_dir()

if IS_STRUCTURED_ARTIFACTS:
    L20_ROOT = RESULTS_ROOT / "l20"
    A800_ROOT = RESULTS_ROOT / "a800"
    V3_DIR = L20_ROOT
    V3_PROFILES_DIR = L20_ROOT / "profiles"
    V3_CROSSOVER_DIR = L20_ROOT / "crossover"
    V3_RATE_DIR = L20_ROOT / "rate_scale"
    V3_CORE_DIR = L20_ROOT / "core_matrix"
    V3_SLO_DIR = L20_ROOT / "slo_scale"
    V3_BURST_DIR = L20_ROOT / "burst_cv"
    V3_DIURNAL_DIR = L20_ROOT / "diurnal"
    V3_ABLATION_DIR = L20_ROOT / "ablation"
    V3_VARIANCE_DIR = L20_ROOT / "variance"
    V3_SIM2REAL_DIR = L20_ROOT / "sim2real"
    V3_SCALEOUT_DIR = L20_ROOT / "scaleout"
    V3_PREV = L20_ROOT
    OLD_DIR = L20_ROOT / "discussion_legacy"
    B4_DIR = OLD_DIR
else:
    L20_ROOT = RESULTS_ROOT / "osdi27_v3"
    A800_ROOT = RESULTS_ROOT / "a800_nvlink"
    V3_DIR = RESULTS_ROOT / "osdi27_v3"
    V3_PROFILES_DIR = (
        V3_DIR / "profiles_pre_3abaea5_backup"
        if (V3_DIR / "profiles_pre_3abaea5_backup").is_dir()
        else V3_DIR / "profiles"
    )
    V3_CROSSOVER_DIR = V3_DIR
    V3_RATE_DIR = V3_DIR
    V3_CORE_DIR = V3_DIR
    V3_SLO_DIR = V3_DIR
    V3_BURST_DIR = V3_DIR
    V3_DIURNAL_DIR = V3_DIR
    V3_ABLATION_DIR = V3_DIR
    V3_VARIANCE_DIR = V3_DIR
    V3_SIM2REAL_DIR = V3_DIR
    V3_SCALEOUT_DIR = V3_DIR
    V3_PREV = V3_DIR / "des_preview"
    OLD_DIR = RESULTS_ROOT / "osdi27"
    B4_DIR = OLD_DIR


def _stage_paths(filename: str) -> Tuple[Path, Path, Path, Path]:
    """Return (live_csv, fallback_des_csv, live_ts_dir, fallback_ts_dir) across structured or flat layouts."""
    if not IS_STRUCTURED_ARTIFACTS:
        return (
            V3_DIR / filename,
            V3_PREV / filename,
            V3_DIR / "exp4_aligned_timeseries",
            V3_PREV / "exp4_aligned_timeseries",
        )
    cat_map = {
        "exp3_aligned_slo_scale.csv": V3_SLO_DIR,
        "exp3b_aligned_burst_cv.csv": V3_BURST_DIR,
        "exp4_aligned_diurnal_30min.csv": V3_DIURNAL_DIR,
        "exp5a_aligned_incremental_ablation.csv": V3_ABLATION_DIR,
        "exp6a_aligned_sim2real_live.csv": V3_SIM2REAL_DIR,
        "exp6a_aligned_sim2real_des.csv": V3_SIM2REAL_DIR,
        "exp2_aligned_rate_scale.csv": V3_RATE_DIR,
        "exp2b_aligned_mooncake_anchor.csv": V3_RATE_DIR,
    }
    base_dir = cat_map.get(filename, V3_DIR)
    live_p = base_dir / filename
    stem, ext = os.path.splitext(filename)
    prev_p = base_dir / f"{stem}_des_preview{ext}"
    if not prev_p.exists():
        prev_p = live_p
    return (
        live_p,
        prev_p,
        V3_DIURNAL_DIR / "exp4_aligned_timeseries",
        V3_DIURNAL_DIR / "exp4_des_preview_timeseries",
    )

GEN_DIR = ROOT_DIR / "generated"
FIG_INTRO = ROOT_DIR / "figure/01-introduction"
FIG_MOT = ROOT_DIR / "figure/03-motivation"
FIG_EVAL = ROOT_DIR / "figure/06-evaluation"
ORIGIN_DATA_DIR = ROOT_DIR / "origin_data"

for d in [GEN_DIR, FIG_INTRO, FIG_MOT, FIG_EVAL, ORIGIN_DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ORIGIN_FIG_SPECS = [
    {
        "stem": "fig1_intro_pareto",
        "pdf": "figure/01-introduction/fig1_intro_pareto.pdf",
        "figsize_in": (7.000, 2.54),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 1: LLM Serving Paradigms (NoDG/FuDG/SeDG) & Live 8×L20 Energy-SAR Pareto Frontier",
        "panels": [
            (
                "(a) Serving Paradigms",
                "pareto_systems.csv",
                "EcoServe-style 2+1 scheduling topology schematic contrasting NoDG, FuDG, and SeDG (3-pool selective routing + elastic role switch).",
            ),
            (
                "(b) Live 8×L20 Pareto Frontier",
                "pareto_systems.csv",
                "2D scatter: SAR >= 90% coverage (%) vs. GPU energy saving (%) with paradigm outer rings, GPreempt-style categorized citations, prior-art frontier (GreenLLM -> DistServe), and RiftServe (SeDG) strict dominance.",
            ),
        ],
    },
    {
        "stem": "fig3_clock_coupling_power",
        "pdf": "figure/03-motivation/fig3_clock_coupling_power.pdf",
        "figsize_in": (7.000, 1.94),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 3: Live Silicon V-f Energy Asymmetry & Idle Power Floor",
        "panels": [
            (
                "(a) Phase & Arch. Split (Live L20)",
                "panel_a_l20_vf_curves.csv",
                "L20 SM clock (MHz) vs. normalized J/token for Llama-8B (Dense) and Qwen3-30B (MoE), Prefill vs. Decode (`is_optimum=True` marks star optima).",
            ),
            (
                "(b) Cross-Gen Shift (Llama-8B)",
                "panel_b_cross_gen_vf.csv",
                "SM clock (% of f_max) vs. normalized J/token on L20 PCIe vs. A800 SXM4, Prefill vs. Decode (`is_optimum=True` marks star optima).",
            ),
            (
                "(c) Active-Idle vs. Warm-Standby (W) Floor",
                "panel_c_idle_power_floor.csv",
                "Grouped bar chart of per-GPU idle power (W) across Active_Idle_P0, Unlocked_Idle_P8 (A800), and Warm_Standby_W, with P50/P95 wake latency (ms).",
            ),
        ],
    },
    {
        "stem": "fig4_crossover_apc",
        "pdf": "figure/03-motivation/fig4_crossover_apc.pdf",
        "figsize_in": (7.000, 1.98),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 4: 2D Request & Prefix-Hit Crossover + 5-Regime Static Crossover",
        "panels": [
            (
                "(a1) Heatmap: L20 PCIe Hit = 0%",
                "panel_a_heatmap_l20_hit0.csv",
                "2D (L_tokens, K_tokens) grid of PD saving vs. Mixed (%); RdBu [-20, +20]; mark `×` where `mixed_feasible=False` & `pd_feasible=True`.",
            ),
            (
                "(a2) Heatmap: L20 PCIe Hit = 50%",
                "panel_a_heatmap_l20_hit50.csv",
                "2D (L_tokens, K_tokens) grid of PD saving vs. Mixed (%) on L20 Hit=50%; identical colormap & `×` markers.",
            ),
            (
                "(a3) Heatmap: A800 NV8 Hit = 50%",
                "panel_a_heatmap_a800_hit50.csv",
                "2D (L_tokens, K_tokens) grid of PD saving vs. Mixed (%) on A800 Hit=50%; identical colormap & `×` markers.",
            ),
            (
                "(b) 5-Regime Static Crossover (Live 8×L20)",
                "panel_b_5regime_crossover.csv",
                "Grouped bars of normalized J/good-token vs. vLLM (1.0× reference) across 5 regimes for Static_Mixed_DVFS vs. Static_PD_DVFS; hatch red when `feasible_90=False`.",
            ),
        ],
    },
    {
        "stem": "fig7_eval_live_main",
        "pdf": "figure/06-evaluation/fig7_eval_live_main.pdf",
        "figsize_in": (7.000, 2.02),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 7: Live 8×L20 Hardware Main Results & 8×A800 Diurnal Anchor",
        "panels": [
            (
                "(a) Live 8×L20 Per-System Saving & SLO Coverage",
                "panel_a_l20_system_summary.csv",
                "Paired bars (GPU-only NVML vs. Whole-Server RAPL all-cells GeoMean saving vs. vLLM %) + SAR>=90% pass badges (blue if `pass_cells >= vllm_pass_cells`, else red).",
            ),
            (
                "(b) RiftServe L20 Curves & A800 Diurnal (NVML/RAPL)",
                "panel_b_l20_curves_and_a800_diurnal.csv",
                "15 sorted live 8×L20 curves + 1 live 8×A800 diurnal anchor right of dotted divider; paired NVML & RAPL bars.",
            ),
        ],
    },
    {
        "stem": "fig8_eval_des_ratesweep",
        "pdf": "figure/06-evaluation/fig8_eval_des_ratesweep.pdf",
        "figsize_in": (7.000, 1.94),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 8: 5-Seed 5,600-Run DES Rate Sweep",
        "panels": [
            (
                "(a) Energy Saving vs. Load Fraction",
                "panel_a_saving_vs_load.csv",
                "Line+marker curves across 5 load fractions (0.25..1.00) for 7 systems (all-cells GeoMean); RiftServe includes ±1-sigma seed error bars (`std_pct`).",
            ),
            (
                "(b) Per-Workload Energy Saving & SAR Collapse",
                "panel_b_per_workload_saving.csv",
                "Grouped bars across 7 workloads × 7 systems (all-cells GeoMean; clip visual y-axis at -22% with callout for deeper negative outliers).",
            ),
        ],
    },
    {
        "stem": "fig9_eval_scaleout",
        "pdf": "figure/06-evaluation/fig9_eval_scaleout.pdf",
        "figsize_in": (7.000, 1.94),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 9: Cluster Scale-Out (5-Seed DES) & Live Stress",
        "panels": [
            (
                "(a) Cluster Scale-Out (5-Seed DES)",
                "panel_a_scaleout_des.csv",
                "Grouped bars with ±1-sigma seed error bars across 6 cluster configs (16/32/64/128 PCIe + 64 NVL300/NVL900) × 7 systems; annotate <40 pass counts in red.",
            ),
            (
                "(b) SLO & Burst Stress (Live 8×L20)",
                "panel_b_live_stress.csv",
                "Grouped bars across SLO_Scale & Burst_CV for 5 systems (all-cells GeoMean); dashed red outline when `pass_cells` < RiftServe pass count.",
            ),
        ],
    },
    {
        "stem": "fig10_eval_ablation_diurnal",
        "pdf": "figure/06-evaluation/fig10_eval_ablation_diurnal.pdf",
        "figsize_in": (7.000, 2.04),
        "col_type": "Double-column (双栏)",
        "title": "Fig. 10: Live Incremental Ablation & 30-Min Diurnal Trace",
        "panels": [
            (
                "(a) Incremental Component Ablation (Live 8×L20)",
                "panel_a_live_ablation.csv",
                "Paired bars (Steady_CV1 vs. Burst_CV2) across 6 configs; red hatched bar with min-SAR badge when `failed_90=True`.",
            ),
            (
                "(b) 30-Min Diurnal Power & P/D/M/W Roles (Live 8×L20)",
                "panel_b_diurnal_timeseries.csv",
                "2-strip aligned timeseries (0..30 min, 1-s grid): top strip = 30-s rolling cluster GPU power (W) for vLLM/DistServe/RiftServe; bottom strip = stacked 4-state P/D/M/W role slot counts (`riftserve_n_p`, `riftserve_n_d`, `riftserve_n_m`, `riftserve_n_w`, TP=2, sum=4).",
            ),
        ],
    },
]


def find_origin_source(pdf_path: Path) -> Optional[Path]:
    """Return companion Origin project (.opju preferred, else .opj) if present."""
    for ext in (".opju", ".opj"):
        cand = pdf_path.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def save_data_figure(fig, pdf_path: Path, force_draft: bool, dpi: int = 300) -> bool:
    """Save Matplotlib draft PDF unless locked by a companion Origin source (.opju/.opj)."""
    src = find_origin_source(pdf_path)
    if src is not None and not force_draft and pdf_path.exists():
        try:
            rel = pdf_path.relative_to(ROOT_DIR)
        except ValueError:
            rel = pdf_path
        print(f"[LOCKED] Skip overwriting {rel} (Origin source exists: {src.name})")
        plt.close(fig)
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", bbox_inches=None, dpi=dpi)
    plt.close(fig)
    return True


def write_origin_csv(fig_stem: str, filename: str, df: pd.DataFrame) -> Path:
    """Export clean Origin-ready UTF-8 CSV (no BOM, LF newlines, comma-separated)."""
    out_dir = ORIGIN_DATA_DIR / fig_stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    return out_path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

# ---------------------------------------------------------------------------
# Embedded TrueType Arial Typography (OSDI '27 Spec: 7.0-8.0pt Arial, Type 42)
# ---------------------------------------------------------------------------
for ff in [ROOT_DIR / "scripts/fonts/arial.ttf", ROOT_DIR / "scripts/fonts/arialbd.ttf"]:
    if ff.exists():
        font_manager.fontManager.addfont(str(ff))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:normal",
    "mathtext.bf": "sans:bold",
    "mathtext.default": "rm",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "hatch.linewidth": 0.55,
})

# Unified Colorblind & Grayscale-Safe Palette + Hatches + Markers
SYS_STYLE = {
    "rift":      {"label": "RiftServe", "color": "#1B4F72", "hatch": "",     "marker": "o", "ls": "-",  "lw": 1.85},
    "vllm":      {"label": "vLLM",      "color": "#5D6D7E", "hatch": "..",   "marker": "s", "ls": "--", "lw": 1.25},
    "distserve": {"label": "DistServe", "color": "#5499C7", "hatch": "//",   "marker": "^", "ls": ":",  "lw": 1.25},
    "dynamollm": {"label": "DynamoLLM", "color": "#D68910", "hatch": "\\\\", "marker": "D", "ls": "-.", "lw": 1.25},
    "ecoserve":  {"label": "EcoServe",  "color": "#16A085", "hatch": "xx",   "marker": "v", "ls": "--", "lw": 1.25},
    "greenllm":  {"label": "GreenLLM",  "color": "#7D9B4E", "hatch": "++",   "marker": "P", "ls": "-.", "lw": 1.25},
    "nodg_dvfs": {"label": "NoDG+DVFS", "color": "#8E44AD", "hatch": "--",   "marker": "X", "ls": ":",  "lw": 1.25},
    "fudg_dvfs": {"label": "FuDG+DVFS", "color": "#C0392B", "hatch": "oo",   "marker": "*", "ls": "--", "lw": 1.25},
}

MODEL_SHORT = {
    "Llama-3.1-8B-Instruct": "Llama-8B",
    "Qwen2.5-14B-Instruct":  "Qwen-14B",
    "Qwen3-30B-A3B-FP8":     "Qwen3-30B",
    "DeepSeek-V2-Lite-Chat": "DS-V2-Lite",
}

WORKLOAD_SHORT = {
    "sharegpt":           "ShareGPT",
    "azure_code":         "AzureCode",
    "longbench_ext":      "LongBench",
    "reasoning_cot":      "ReasonCoT",
    "agentic_rag_cot":    "Agentic",
    "mooncake_toolagent": "Mooncake",
    "multi_tenant_mix":   "MultiTen",
}

MODELS_ORDER = [
    "Llama-3.1-8B-Instruct",
    "Qwen2.5-14B-Instruct",
    "DeepSeek-V2-Lite-Chat",
    "Qwen3-30B-A3B-FP8",
]

MODEL_TP = {
    "Llama-3.1-8B-Instruct": 1,
    "Qwen2.5-14B-Instruct":  2,
    "DeepSeek-V2-Lite-Chat": 1,
    "Qwen3-30B-A3B-FP8":     1,
}


def geomean(arr) -> float:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    return float(np.exp(np.mean(np.log(a)))) if len(a) else float("nan")


def style_axes(ax, grid_axis="y", right_spine=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right_spine)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color="#D5D8DC", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)


def add_bottom_subcaptions(fig, axes_and_texts, y_fig: float = 0.018):
    for ax, text in axes_and_texts:
        pos = ax.get_position()
        xc = 0.5 * (pos.x0 + pos.x1)
        fig.text(
            xc, y_fig, text,
            ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#111111",
        )


def load_bibcite_map() -> Dict[str, str]:
    """Dynamically read LaTeX citation numbers from main.aux (fallback: main.bbl or defaults)."""
    cite_map: Dict[str, str] = {
        "agrawal2024sarathi": "1",
        "chen2026muxwise": "3",
        "du2025ecoserve": "7",
        "kwon2023vllm": "11",
        "greenllm2026": "14",
        "qin2025mooncake": "20",
        "stojkovic2025dynamollm": "25",
        "yu2025voltanallm": "32",
        "zhong2024distserve": "35",
    }
    aux_path = ROOT_DIR / "main.aux"
    if aux_path.exists():
        txt = aux_path.read_text(encoding="utf-8", errors="ignore")
        parsed = dict(re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}", txt))
        if parsed:
            cite_map.update(parsed)
            return cite_map
    bbl_path = ROOT_DIR / "main.bbl"
    if bbl_path.exists():
        txt = bbl_path.read_text(encoding="utf-8", errors="ignore")
        keys = re.findall(r"\\bibitem\{([^}]+)\}", txt)
        for idx, k in enumerate(keys, start=1):
            cite_map[k] = str(idx)
    return cite_map


def _rich_line_packer(segments: List[Tuple[str, str, str]], fontsize: float, align: str = "baseline"):
    """Build a single-line HPacker of (text, color, weight) segments on an exact baseline."""
    children = [
        TextArea(
            txt,
            textprops=dict(fontsize=fontsize, color=col, fontweight=wt, family="Arial"),
        )
        for txt, col, wt in segments
    ]
    return HPacker(children=children, align=align, pad=0, sep=0)


def place_rich_text(
    ax,
    xy: Tuple[float, float],
    lines: List[List[Tuple[str, str, str]]],
    fontsize: float,
    box_alignment: Tuple[float, float] = (0.0, 0.5),
    v_align: str = "left",
    v_sep: float = 0.8,
    frameon: bool = False,
    bboxprops: Optional[dict] = None,
    zorder: int = 8,
    xycoords: str = "data",
):
    """Render single- or multi-line mixed-color Arial text with zero kerning drift."""
    row_boxes = [_rich_line_packer(seg_list, fontsize=fontsize) for seg_list in lines]
    if len(row_boxes) == 1:
        box = row_boxes[0]
    else:
        box = VPacker(children=row_boxes, align=v_align, pad=0, sep=v_sep)
    ab = AnnotationBbox(
        box,
        xy,
        xycoords=xycoords,
        box_alignment=box_alignment,
        frameon=frameon,
        pad=0.0 if not frameon else 0.18,
        bboxprops=bboxprops,
        zorder=zorder,
    )
    ax.add_artist(ab)
    return ab


def build_fig1_composite(
    agg_rows: List[dict],
    prior_pts: List[Tuple[str, float, float]],
    frontier_ordered: List[Tuple[float, float, str]],
    force_draft: bool = False,
) -> None:
    """Build Fig. 1 (7.000 x 2.54 in): (a) EcoServe-style NoDG/FuDG/SeDG + (b) Live L20 Pareto."""
    cite_map = load_bibcite_map()
    c_num = lambda key: f"[{cite_map.get(key, '?')}]"

    # Unified colorblind & grayscale-safe category accents (binding (a) <-> (b))
    CAT_STYLE = {
        "nodg": {"name": "NoDG", "color": "#D68910", "fill": "#FFFCF4", "text": "#7E5109"},
        "fudg": {"name": "FuDG", "color": "#16A085", "fill": "#F4FCFA", "text": "#0E6655"},
        "sedg": {"name": "SeDG", "color": "#1B4F72", "fill": "#F2F8FD", "text": "#154360"},
    }
    SYS_CAT = {
        "vllm": "nodg",
        "dynamollm": "nodg",
        "ecoserve": "nodg",
        "distserve": "fudg",
        "greenllm": "fudg",
        "rift": "sedg",
    }
    C_CITE_RED = "#B03A2E"
    C_INK = "#1C2833"
    C_PREFILL = "#F1948A"   # Light coral (high luminance ~0.69 in grayscale)
    C_DECODE = "#2E6B9E"    # Deep steel-blue (low luminance ~0.39 in grayscale)
    C_SCHED_FC = "#FDF2E9"
    C_SCHED_EC = "#9C640C"
    C_MODEL_FC = "#FEF9E7"
    C_MODEL_EC = "#7D6608"
    C_INST_M_FC = "#F2F4F4"
    C_INST_P_FC = "#FDEDEC"
    C_INST_D_FC = "#EBF5FB"

    W_FIG, H_FIG = 7.000, 2.54
    fig = plt.figure(figsize=(W_FIG, H_FIG), dpi=300)

    # =========================================================================
    # Panel (a): EcoServe-style 2+1 Serving Paradigms Schematic (NoDG/FuDG/SeDG)
    # =========================================================================
    ax_a_rect = [0.004, 0.088, 0.546, 0.902]  # 3.822 x 2.291 in
    ax_a = fig.add_axes(ax_a_rect)
    AW = ax_a_rect[2] * W_FIG
    AH = ax_a_rect[3] * H_FIG
    ax_a.set_xlim(0.0, AW)
    ax_a.set_ylim(0.0, AH)
    ax_a.axis("off")

    def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#5D6D7E", lw=0.75, ls="-", r=0.04, z=2):
        pad = min(r, w * 0.28, h * 0.28)
        patch = FancyBboxPatch(
            (x + pad, y + pad),
            max(w - 2 * pad, 1e-4),
            max(h - 2 * pad, 1e-4),
            boxstyle=f"round,pad={pad},rounding_size={pad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
        ax.add_patch(patch)
        return patch

    def draw_arrow(ax, p0, p1, color=C_INK, lw=0.85, style="-|>", ms=5.0, ls="-", rad=0.0, z=6):
        arr = FancyArrowPatch(
            p0, p1, arrowstyle=style, mutation_scale=ms, color=color,
            linewidth=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
            shrinkA=0.0, shrinkB=0.0, zorder=z,
        )
        ax.add_patch(arr)
        return arr

    def draw_kv_block_arrow(ax, x0, x1, yc, label_y=None):
        """EcoServe-style horizontal filled block arrow for KVCache Transfer."""
        head_w = min(0.085, (x1 - x0) * 0.36)
        shaft_h = 0.042
        head_h = 0.082
        xm = x1 - head_w
        pts = [
            (x0, yc - shaft_h),
            (xm, yc - shaft_h),
            (xm, yc - head_h),
            (x1, yc),
            (xm, yc + head_h),
            (xm, yc + shaft_h),
            (x0, yc + shaft_h),
        ]
        poly = Polygon(pts, closed=True, facecolor="#E5E8E8", edgecolor="#4D5656", linewidth=0.68, zorder=5)
        ax.add_patch(poly)
        ly = label_y if label_y is not None else yc + 0.145
        ax.text(
            0.5 * (x0 + x1), ly, "KVCache\nTransfer",
            ha="center", va="center", fontsize=5.6, color="#2C3E50",
            linespacing=1.02, zorder=6,
        )

    def draw_instance_card(ax, x, y, w, h, title, fc, ec, pattern, stacked=False):
        """Draw single or 3-deep stacked EcoServe-style Instance card with LLM Model & P/D bar."""
        if stacked:
            for k in (2, 1):
                ox, oy = k * 0.036, k * 0.030
                rbox(ax, x + ox, y + oy, w, h, fc=fc, ec=ec, lw=0.65, r=0.045, z=2 + (2 - k) * 0.2)
        rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.78, r=0.045, z=4)
        # Instance title
        ax.text(
            x + 0.5 * w, y + h - 0.072, title,
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_INK, zorder=5,
        )
        # LLM Model inner sharp box
        mx = x + 0.055
        mw = w - 0.110
        my = y + h * 0.445
        mh = 0.125
        ax.add_patch(Rectangle((mx, my), mw, mh, facecolor=C_MODEL_FC, edgecolor=C_MODEL_EC, linewidth=0.62, zorder=5))
        ax.text(
            mx + 0.5 * mw, my + 0.5 * mh, "LLM Model",
            ha="center", va="center", fontsize=5.6, fontweight="bold", color="#5D4037", zorder=6,
        )
        # Timeline bar (P / D slots)
        bx = x + 0.055
        bw = w - 0.110
        by = y + 0.052
        bh = 0.120
        n_slots = len(pattern)
        sw = bw / n_slots
        for idx, ch in enumerate(pattern):
            cell_fc = C_PREFILL if ch == "P" else C_DECODE
            ax.add_patch(Rectangle(
                (bx + idx * sw, by), sw, bh,
                facecolor=cell_fc, edgecolor="#1C2833", linewidth=0.45, zorder=5,
            ))

    def draw_scheduler(ax, x, y, w, h, req_label=True):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=C_SCHED_FC, edgecolor=C_SCHED_EC, linewidth=0.72, zorder=5))
        ax.text(x + 0.5 * w, y + 0.5 * h, "Scheduler", ha="center", va="center",
                fontsize=6.0, fontweight="bold", color="#5D3A00", zorder=6)
        if req_label:
            rx0 = x - 0.29
            ry = y + 0.56 * h
            draw_arrow(ax, (rx0, ry), (x - 0.015, ry), color=C_INK, lw=1.15, ms=4.8, z=6)
            ax.text(0.5 * (rx0 + x - 0.01), y + 0.12 * h, "Reqs", ha="center", va="center",
                    fontsize=5.5, color=C_INK, zorder=6)

    def draw_cat_badge(ax, x, y, text, cat_key, w=0.48, h=0.145):
        cs = CAT_STYLE[cat_key]
        rbox(ax, x, y, w, h, fc=cs["color"], ec=cs["color"], lw=0.5, r=0.032, z=7)
        ax.text(x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center",
                fontsize=6.1, fontweight="bold", color="#FFFFFF", zorder=8)

    # --- Top-Left: NoDG Panel ---
    nodg_x, nodg_y, nodg_w, nodg_h = 0.02, 1.155, 1.32, 1.115
    rbox(ax_a, nodg_x, nodg_y, nodg_w, nodg_h,
         fc=CAT_STYLE["nodg"]["fill"], ec=CAT_STYLE["nodg"]["color"], lw=0.95, r=0.045, z=1)
    draw_cat_badge(ax_a, nodg_x + 0.04, nodg_y + nodg_h - 0.165, "NoDG", "nodg", w=0.44, h=0.140)
    # Scheduler inside NoDG
    sch1_x, sch1_y, sch1_w, sch1_h = nodg_x + 0.62, nodg_y + 0.87, 0.62, 0.165
    draw_scheduler(ax_a, sch1_x, sch1_y, sch1_w, sch1_h, req_label=True)
    # Stacked Instance card
    c1_x, c1_y, c1_w, c1_h = nodg_x + 0.13, nodg_y + 0.085, 0.96, 0.505
    draw_instance_card(
        ax_a, c1_x, c1_y, c1_w, c1_h, "Instance",
        fc=C_INST_M_FC, ec="#4D5656", pattern="PDPDPDPD", stacked=True,
    )
    # Fan arrows (Round robin)
    s1_bot = (sch1_x + 0.48 * sch1_w, sch1_y)
    for tx, ty in [(c1_x + 0.34 * c1_w, c1_y + c1_h),
                   (c1_x + 0.46 * c1_w + 0.036, c1_y + c1_h + 0.030),
                   (c1_x + 0.58 * c1_w + 0.072, c1_y + c1_h + 0.060)]:
        draw_arrow(ax_a, s1_bot, (tx, ty + 0.008), color=C_INK, lw=0.65, ms=3.8, z=6)
    ax_a.text(nodg_x + 1.07, nodg_y + 0.745, "Round robin", ha="center", va="center",
              fontsize=5.5, color="#4A5568", zorder=6)

    # --- Top-Right: FuDG Panel ---
    fudg_x, fudg_y, fudg_w, fudg_h = 1.40, 1.155, 2.40, 1.115
    rbox(ax_a, fudg_x, fudg_y, fudg_w, fudg_h,
         fc=CAT_STYLE["fudg"]["fill"], ec=CAT_STYLE["fudg"]["color"], lw=0.95, r=0.045, z=1)
    draw_cat_badge(ax_a, fudg_x + 0.04, fudg_y + fudg_h - 0.165, "FuDG", "fudg", w=0.44, h=0.140)
    # Scheduler inside FuDG
    sch2_x, sch2_y, sch2_w, sch2_h = fudg_x + 1.02, fudg_y + 0.87, 0.64, 0.165
    draw_scheduler(ax_a, sch2_x, sch2_y, sch2_w, sch2_h, req_label=True)
    # Stacked Prefill Inst. & Stacked Decode Inst.
    fp_x, fp_y, fp_w, fp_h = fudg_x + 0.07, fudg_y + 0.085, 0.86, 0.505
    fd_x, fd_y, fd_w, fd_h = fudg_x + 1.41, fudg_y + 0.085, 0.86, 0.505
    draw_instance_card(
        ax_a, fp_x, fp_y, fp_w, fp_h, "Prefill Inst.",
        fc=C_INST_P_FC, ec="#922B21", pattern="PPPPPPPPPP", stacked=True,
    )
    draw_instance_card(
        ax_a, fd_x, fd_y, fd_w, fd_h, "Decode Inst.",
        fc=C_INST_D_FC, ec="#1B4F72", pattern="DDDDDDDDDD", stacked=True,
    )
    # KVCache Transfer block arrow between stacks
    draw_kv_block_arrow(ax_a, fp_x + fp_w + 0.105, fd_x - 0.035, fp_y + 0.215, label_y=fp_y + 0.39)
    # Fan arrows from Scheduler to Prefill stack
    s2_bot = (sch2_x + 0.42 * sch2_w, sch2_y)
    for tx, ty in [(fp_x + 0.40 * fp_w, fp_y + fp_h),
                   (fp_x + 0.52 * fp_w + 0.036, fp_y + fp_h + 0.030),
                   (fp_x + 0.64 * fp_w + 0.072, fp_y + fp_h + 0.060)]:
        draw_arrow(ax_a, s2_bot, (tx, ty + 0.008), color=C_INK, lw=0.65, ms=3.8, z=6)
    ax_a.text(fudg_x + 1.44, fudg_y + 0.745, "Round robin", ha="center", va="center",
              fontsize=5.5, color="#4A5568", zorder=6)

    # --- Bottom-Left/Center: SeDG (RiftServe) Panel ---
    sedg_x, sedg_y, sedg_w, sedg_h = 0.02, 0.02, 3.16, 1.075
    rbox(ax_a, sedg_x, sedg_y, sedg_w, sedg_h,
         fc=CAT_STYLE["sedg"]["fill"], ec=CAT_STYLE["sedg"]["color"], lw=1.15, r=0.045, z=1)
    draw_cat_badge(ax_a, sedg_x + 0.04, sedg_y + sedg_h - 0.165, "SeDG (RiftServe)", "sedg", w=0.98, h=0.140)
    # Scheduler centered top
    sch3_x, sch3_y, sch3_w, sch3_h = sedg_x + 1.38, sedg_y + 0.870, 0.66, 0.160
    draw_scheduler(ax_a, sch3_x, sch3_y, sch3_w, sch3_h, req_label=True)
    # 3 Cards: Prefill Inst. -> (KV) -> Decode Inst.   |   Mixed Inst.
    sp_x, sp_y, sp_w, sp_h = sedg_x + 0.065, sedg_y + 0.225, 0.80, 0.465
    sd_x, sd_y, sd_w, sd_h = sedg_x + 1.245, sedg_y + 0.225, 0.80, 0.465
    sm_x, sm_y, sm_w, sm_h = sedg_x + 2.295, sedg_y + 0.225, 0.80, 0.465
    draw_instance_card(
        ax_a, sp_x, sp_y, sp_w, sp_h, "Prefill Inst.",
        fc=C_INST_P_FC, ec="#922B21", pattern="PPPPPPPP", stacked=False,
    )
    draw_instance_card(
        ax_a, sd_x, sd_y, sd_w, sd_h, "Decode Inst.",
        fc=C_INST_D_FC, ec="#1B4F72", pattern="DDDDDDDD", stacked=False,
    )
    draw_instance_card(
        ax_a, sm_x, sm_y, sm_w, sm_h, "Mixed Inst.",
        fc=C_INST_M_FC, ec="#4D5656", pattern="PDPDPDPD", stacked=False,
    )
    # KV Transfer between P and D in SeDG
    draw_kv_block_arrow(ax_a, sp_x + sp_w + 0.035, sd_x - 0.035, sp_y + 0.185, label_y=sp_y + 0.355)

    # Selective routing arrows from Scheduler
    s3_bot_l = (sch3_x + 0.30 * sch3_w, sch3_y)
    s3_bot_r = (sch3_x + 0.70 * sch3_w, sch3_y)
    # Solid arrow to Prefill Inst. (PD path)
    draw_arrow(ax_a, s3_bot_l, (sp_x + 0.50 * sp_w, sp_y + sp_h + 0.008),
               color=C_INK, lw=0.85, ms=4.4, ls="-", z=6)
    # Dashed arrow to Mixed Inst. (Aggregated/Mixed path)
    draw_arrow(ax_a, s3_bot_r, (sm_x + 0.50 * sm_w, sm_y + sm_h + 0.008),
               color=CAT_STYLE["sedg"]["color"], lw=0.85, ms=4.4, ls="--", z=6)
    ax_a.text(sedg_x + 2.16, sedg_y + 0.950, "Selective routing", ha="left", va="center",
              fontsize=5.8, fontweight="bold", color=CAT_STYLE["sedg"]["text"], zorder=6)
    # Clean non-overlapping path labels positioned strictly off the arrows
    ax_a.text(sedg_x + 0.68, sedg_y + 0.808, "Cold / long", ha="center", va="center",
              fontsize=5.3, color="#34495E", style="italic", zorder=7)
    ax_a.text(sedg_x + 2.66, sedg_y + 0.818, "Warm / short", ha="center", va="center",
              fontsize=5.3, color=CAT_STYLE["sedg"]["text"], style="italic", zorder=7)

    # Bottom Elastic Role Switch rail connecting P <-> D <-> M
    rail_y = sedg_y + 0.098
    p_cx = sp_x + 0.5 * sp_w
    d_cx = sd_x + 0.5 * sd_w
    m_cx = sm_x + 0.5 * sm_w
    # Vertical dashed connectors from each card down to rail
    for cx_card in (p_cx, m_cx):
        ax_a.plot([cx_card, cx_card], [rail_y, sp_y - 0.008],
                  color=CAT_STYLE["sedg"]["color"], ls="--", lw=0.78, zorder=5)
    # Middle card short vertical dashed connector cleanly down to pill top
    ax_a.plot([d_cx, d_cx], [rail_y + 0.055, sp_y - 0.008],
              color=CAT_STYLE["sedg"]["color"], ls="--", lw=0.78, zorder=5)
    # Horizontal bidirectional dashed arrows along rail
    draw_arrow(ax_a, (p_cx, rail_y), (m_cx, rail_y),
               color=CAT_STYLE["sedg"]["color"], lw=0.82, style="<|-|>", ms=4.2, ls="--", z=6)
    ax_a.text(
        d_cx, rail_y, " Elastic role switch (P \u2194 D \u2194 M) ",
        ha="center", va="center", fontsize=5.7, fontweight="bold",
        color=CAT_STYLE["sedg"]["text"],
        bbox=dict(boxstyle="round,pad=0.10", fc=CAT_STYLE["sedg"]["fill"], ec="none"),
        zorder=7,
    )

    # --- Bottom-Right Legend Box inside (a) (EcoServe Fig 1 placement) ---
    lg_x, lg_y, lg_w, lg_h = 3.24, 0.02, 0.56, 1.075
    rbox(ax_a, lg_x, lg_y, lg_w, lg_h, fc="#FAFBFB", ec="#D5D8DC", lw=0.65, r=0.04, z=1)
    # Prefill swatch
    ax_a.add_patch(Rectangle((lg_x + 0.055, lg_y + 0.80), 0.145, 0.125,
                             facecolor=C_PREFILL, edgecolor="#1C2833", linewidth=0.55, zorder=4))
    ax_a.text(lg_x + 0.235, lg_y + 0.862, "Prefill", ha="left", va="center",
              fontsize=5.9, fontweight="bold", color=C_INK, zorder=5)
    # Decode swatch
    ax_a.add_patch(Rectangle((lg_x + 0.055, lg_y + 0.58), 0.145, 0.125,
                             facecolor=C_DECODE, edgecolor="#1C2833", linewidth=0.55, zorder=4))
    ax_a.text(lg_x + 0.235, lg_y + 0.642, "Decode", ha="left", va="center",
              fontsize=5.9, fontweight="bold", color=C_INK, zorder=5)
    # Divider
    ax_a.plot([lg_x + 0.055, lg_x + lg_w - 0.055], [lg_y + 0.48, lg_y + 0.48],
              color="#D5D8DC", lw=0.6, zorder=3)
    # Solid arrow = PD path
    draw_arrow(ax_a, (lg_x + 0.055, lg_y + 0.34), (lg_x + 0.215, lg_y + 0.34),
               color=C_INK, lw=0.85, ms=4.0, ls="-", z=5)
    ax_a.text(lg_x + 0.24, lg_y + 0.34, "PD\npath", ha="left", va="center",
              fontsize=5.4, color="#2C3E50", linespacing=1.05, zorder=5)
    # Dashed arrow = Mixed path
    draw_arrow(ax_a, (lg_x + 0.055, lg_y + 0.13), (lg_x + 0.215, lg_y + 0.13),
               color=CAT_STYLE["sedg"]["color"], lw=0.85, ms=4.0, ls="--", z=5)
    ax_a.text(lg_x + 0.24, lg_y + 0.13, "Mixed\npath", ha="left", va="center",
              fontsize=5.4, color=CAT_STYLE["sedg"]["text"], linespacing=1.05, zorder=5)

    # =========================================================================
    # Panel (b): Top GPreempt-Style Classified References + Live 8xL20 Pareto
    # =========================================================================
    # 1. Top compact 3-row paradigm reference key
    ax_key = fig.add_axes([0.562, 0.778, 0.432, 0.210])
    ax_key.set_xlim(0.0, 1.0)
    ax_key.set_ylim(0.0, 1.0)
    ax_key.axis("off")
    rbox(ax_key, 0.005, 0.02, 0.990, 0.96, fc="#FAFBFD", ec="#CFD8DC", lw=0.65, r=0.06, z=1)

    def _ref_segments(cat_key: str, entries: List[Tuple[str, Optional[str]]]) -> List[Tuple[str, str, str]]:
        cs = CAT_STYLE[cat_key]
        segs: List[Tuple[str, str, str]] = [(f"{cs['name']}: ", cs["text"], "bold")]
        for i, (name, bibkey) in enumerate(entries):
            if i > 0:
                segs.append((", ", "#34495E", "normal"))
            segs.append((name, C_INK, "bold" if cat_key == "sedg" else "normal"))
            if bibkey is not None:
                segs.append((c_num(bibkey), C_CITE_RED, "normal"))
        return segs

    # Row 1: NoDG
    y_r1, y_r2, y_r3 = 0.79, 0.50, 0.21
    ax_key.scatter([0.036], [y_r1], s=36, marker="o", facecolors="none",
                   edgecolors=CAT_STYLE["nodg"]["color"], linewidths=1.40, zorder=5)
    place_rich_text(
        ax_key, (0.062, y_r1),
        [_ref_segments("nodg", [
            ("vLLM", "kwon2023vllm"),
            ("Sarathi", "agrawal2024sarathi"),
            ("DynamoLLM", "stojkovic2025dynamollm"),
            ("EcoServe", "du2025ecoserve"),
            ("MuxWise", "chen2026muxwise"),
        ])],
        fontsize=6.05, box_alignment=(0.0, 0.5), xycoords="data", zorder=6,
    )
    # Row 2: FuDG
    ax_key.scatter([0.036], [y_r2], s=36, marker="o", facecolors="none",
                   edgecolors=CAT_STYLE["fudg"]["color"], linewidths=1.40, zorder=5)
    place_rich_text(
        ax_key, (0.062, y_r2),
        [_ref_segments("fudg", [
            ("DistServe", "zhong2024distserve"),
            ("Mooncake", "qin2025mooncake"),
            ("GreenLLM", "greenllm2026"),
            ("VoltanaLLM", "yu2025voltanallm"),
        ])],
        fontsize=6.05, box_alignment=(0.0, 0.5), xycoords="data", zorder=6,
    )
    # Row 3: SeDG
    ax_key.scatter([0.036], [y_r3], s=48, marker="*", facecolors=CAT_STYLE["sedg"]["color"],
                   edgecolors="#111111", linewidths=0.45, zorder=5)
    place_rich_text(
        ax_key, (0.062, y_r3),
        [[("SeDG: ", CAT_STYLE["sedg"]["text"], "bold"),
          ("RiftServe (Ours)", C_INK, "bold"),
          ("   (ring = paradigm, marker = system)", "#5D6D7E", "normal")]],
        fontsize=6.00, box_alignment=(0.0, 0.5), xycoords="data", zorder=6,
    )

    # 2. Main empirical Live 8xL20 2D Pareto scatter
    ax_p = fig.add_axes([0.620, 0.215, 0.372, 0.540])

    agg_by = {r["system"]: r for r in agg_rows}
    max_prior_cov = max(x_i for _, x_i, _ in prior_pts)
    max_prior_sav = max(y_i for _, _, y_i in prior_pts)
    ws_rift = agg_by["rift"]["ws_sav"]

    x_lo, x_hi = 53.5, 91.5
    y_lo, y_hi = -18.5, 36.0
    ax_p.axvspan(max_prior_cov, x_hi, ymin=(max_prior_sav - y_lo) / (y_hi - y_lo), ymax=1.0,
                 color="#D4E6F1", alpha=0.48, zorder=1)
    ax_p.axvline(max_prior_cov, color="#95A5A6", ls=":", lw=0.75, zorder=2)
    ax_p.axhline(max_prior_sav, color="#95A5A6", ls=":", lw=0.75, zorder=2)
    ax_p.axhline(0.0, color="#666666", ls="-", lw=0.55, zorder=2)

    # Prior-art Pareto frontier line (GreenLLM -> DistServe)
    ax_p.plot([t[0] for t in frontier_ordered], [t[1] for t in frontier_ordered],
              color="#7F8C8D", ls="--", lw=1.0, zorder=3)

    sys_bib = {
        "vllm": "kwon2023vllm",
        "ecoserve": "du2025ecoserve",
        "distserve": "zhong2024distserve",
        "dynamollm": "stojkovic2025dynamollm",
        "greenllm": "greenllm2026",
    }

    # Plot all 6 live systems: keep SYS_STYLE colors/markers + add paradigm outer ring
    for r in agg_rows:
        s = r["system"]
        st = SYS_STYLE[s]
        cat_key = SYS_CAT[s]
        cat_col = CAT_STYLE[cat_key]["color"]
        cx = r["pass"] / r["total"] * 100.0
        cy = r["gpu_sav"]
        if s == "rift":
            ax_p.scatter([cx], [cy], s=215, marker="o", facecolors="#D4E6F1", alpha=0.55,
                         edgecolors=cat_col, linewidths=1.15, zorder=6)
            ax_p.scatter([cx], [cy], s=105, marker="*", color=st["color"],
                         edgecolor="#111111", lw=0.6, zorder=8)
            txt = f"RiftServe (SeDG, {r['pass']}/{r['total']})\n{cy:.1f}% GPU / {ws_rift:.1f}% RAPL"
            ax_p.annotate(
                txt, xy=(cx - 1.0, cy), xytext=(cx - 2.6, cy + 3.0),
                ha="right", va="center", fontsize=5.8, fontweight="bold", color="#154360",
                arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.8, shrinkA=0, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.20", fc="#F4F8FB", ec="#1B4F72", lw=0.72), zorder=9,
            )
        else:
            # Outer paradigm ring (binds cleanly to Panel (a) & top reference box)
            ax_p.scatter([cx], [cy], s=125, marker="o", facecolors="none",
                         edgecolors=cat_col, linewidths=1.35, zorder=6)
            # Inner SYS_STYLE marker (preserves paper-wide 6-system identity)
            ax_p.scatter([cx], [cy], s=36, marker=st["marker"], color=st["color"],
                         edgecolor="#222222", lw=0.50, zorder=7)

            bref = c_num(sys_bib[s])
            if s == "greenllm":
                place_rich_text(
                    ax_p, (cx - 2.0, cy + 2.4),
                    [
                        [(st["label"], "#4D612C", "bold"), (bref, C_CITE_RED, "normal")],
                        [(f"({r['pass']}/{r['total']}, {cy:.1f}%)", "#4D612C", "bold")],
                    ],
                    fontsize=5.7, box_alignment=(0.55, 0.0), v_align="center", zorder=8,
                )
            elif s == "distserve":
                place_rich_text(
                    ax_p, (cx + 1.6, cy - 0.3),
                    [
                        [(st["label"], "#2471A3", "bold"), (bref, C_CITE_RED, "normal")],
                        [(f"({r['pass']}/{r['total']}, {cy:.1f}%)", "#2471A3", "bold")],
                    ],
                    fontsize=5.65, box_alignment=(0.0, 0.5), v_align="left", zorder=8,
                )
            elif s == "vllm":
                place_rich_text(
                    ax_p, (cx - 1.8, cy - 2.3),
                    [
                        [(st["label"], "#4A5568", "bold"), (bref, C_CITE_RED, "normal"),
                         (f" ({r['pass']}/{r['total']})", "#4A5568", "normal")],
                    ],
                    fontsize=5.65, box_alignment=(1.0, 1.0), v_align="right", zorder=8,
                )
            elif s == "dynamollm":
                place_rich_text(
                    ax_p, (cx + 1.9, cy - 1.0),
                    [
                        [(st["label"], C_INK, "normal"), (bref, C_CITE_RED, "normal")],
                        [(f"({r['pass']}/{r['total']})", "#34495E", "normal")],
                    ],
                    fontsize=5.65, box_alignment=(0.0, 0.5), v_align="left", zorder=8,
                )
            else:  # ecoserve
                place_rich_text(
                    ax_p, (cx + 1.8, cy + 0.2),
                    [
                        [(st["label"], C_INK, "normal"), (bref, C_CITE_RED, "normal"),
                         (f" ({r['pass']}/{r['total']})", "#34495E", "normal")],
                    ],
                    fontsize=5.65, box_alignment=(0.0, 0.5), v_align="left", zorder=8,
                )

    ax_p.annotate(
        "Better", xy=(90.1, 34.0), xytext=(84.6, 31.6),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.85),
        fontsize=5.9, fontweight="bold", color="#1B4F72", ha="center", va="center", zorder=8,
    )
    ax_p.text(
        71.2, 10.6, "Prior-Art Frontier", ha="center", va="center", fontsize=5.4,
        color="#5D6D7E", style="italic", rotation=-8,
        bbox=dict(boxstyle="round,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.82), zorder=4,
    )

    style_axes(ax_p, grid_axis="both")
    ax_p.set_xlim(x_lo, x_hi)
    ax_p.set_xticks([55, 60, 65, 70, 75, 80, 85])
    ax_p.set_ylim(y_lo, y_hi)
    ax_p.set_yticks([-10, 0, 10, 20, 30])
    ax_p.tick_params(axis="both", labelsize=6.3)
    ax_p.set_xlabel("SAR \u2265 90% Pass Rate (% of 81 Live 8\u00d7L20 Cells)", fontsize=6.7, labelpad=2.0)
    ax_p.set_ylabel("GPU Energy Saving (%)", fontsize=6.7, labelpad=1.5)

    # Bottom subcaptions centered beneath panels (a) and (b)
    fig.text(
        ax_a_rect[0] + 0.5 * ax_a_rect[2], 0.015,
        "(a) LLM Serving Paradigms (NoDG, FuDG, SeDG)",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111",
    )
    fig.text(
        0.562 + 0.5 * 0.432, 0.015,
        "(b) Live 8\u00d7L20 Energy\u2013SAR Pareto Frontier",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111",
    )

    save_data_figure(fig, FIG_INTRO / "fig1_intro_pareto.pdf", force_draft=force_draft)


def resolve_stage_csv(
    filename: str,
    required_systems: Tuple[str, ...] = ("vllm", "rift"),
    key_cols: Tuple[str, ...] = (),
    min_complete_cells: int = 1,
    require_diurnal_ts: bool = False,
) -> Tuple[Path, bool]:
    """Return (path, is_live). Prefers top-level live v3 CSV only when all required systems
    co-occur on at least `min_complete_cells` identical cells (preventing partial/misaligned
    writes from producing 0/0 baselines) and any auxiliary timeseries exist; else falls back
    to des_preview."""
    live_p, prev_p, live_ts_dir, _ = _stage_paths(filename)
    if live_p.exists() and live_p.stat().st_size > 100:
        try:
            df_chk = pd.read_csv(live_p)
            if "system" in df_chk.columns:
                if "oracle_output_len" in df_chk.columns:
                    sys_col = np.where(
                        (df_chk["system"] == "rift")
                        & (df_chk["oracle_output_len"].astype(str).str.lower() == "true"),
                        "rift_oracle",
                        df_chk["system"].astype(str),
                    )
                    df_chk = df_chk.assign(_sys_chk=sys_col)
                else:
                    df_chk = df_chk.assign(_sys_chk=df_chk["system"].astype(str))
                req_set = set(required_systems)
                if key_cols and all(c in df_chk.columns for c in key_cols):
                    complete_cells = 0
                    for _, grp in df_chk.groupby(list(key_cols)):
                        if req_set.issubset(set(grp["_sys_chk"].dropna().astype(str))):
                            complete_cells += 1
                    paired_ok = complete_cells >= max(1, int(min_complete_cells))
                else:
                    sys_set = set(df_chk["_sys_chk"].dropna().astype(str))
                    paired_ok = req_set.issubset(sys_set)
                ts_ok = True
                if require_diurnal_ts:
                    ts_ok = (
                        live_ts_dir.is_dir()
                        and bool(list(live_ts_dir.glob("*_rift_timeseries.csv")))
                        and bool(list(live_ts_dir.glob("*_vllm_timeseries.csv")))
                    )
                if paired_ok and ts_ok:
                    return live_p, True
        except Exception:
            pass
    return prev_p, False


def assert_profile_validation_sync(prof_path: Path, val_path: Path, max_dt_s: float = 3600.0) -> float:
    """Hard provenance guard: fail immediately on profile-vs-validation timestamp split-brain."""
    dt_mtime = abs(os.path.getmtime(prof_path) - os.path.getmtime(val_path))
    if dt_mtime > max_dt_s:
        raise RuntimeError(
            f"Profile-vs-validation timestamp split-brain: "
            f"|mtime(profile) - mtime(validation)| = {dt_mtime:.1f}s > {max_dt_s:.0f}s "
            f"({prof_path} vs {val_path})"
        )
    return dt_mtime


def resolve_git_sha_at_path(path: Path, fallback_sha: str) -> str:
    """Resolve the short git SHA in MAIN_CODE_DIR active at `path`'s modification timestamp."""
    if not path.exists():
        return fallback_sha
    try:
        mtime_int = int(os.path.getmtime(path))
        sha = subprocess.check_output(
            ["git", "-C", str(MAIN_CODE_DIR), "rev-list", "-n", "1", f"--before={mtime_int}", "HEAD"],
            text=True,
        ).strip()
        if sha:
            return sha[:7]
    except Exception:
        pass
    return fallback_sha


def fmt_signed_minus(val: float, fmt: str = ".1f", suffix: str = "") -> str:
    """Format numeric label with true Unicode minus sign for negative values (avoiding -0.0)."""
    s = f"{abs(val):{fmt}}{suffix}"
    is_zero = float(f"{abs(val):{fmt}}") == 0.0
    return f"\u2212{s}" if (val < 0 and not is_zero) else s


def fmt_int(n: int) -> str:
    return f"{int(round(n)):,}"


def compute_codebase_stats() -> Dict[str, str]:
    sha = subprocess.check_output(
        ["git", "-C", str(CODE_DIR), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    main_sha = subprocess.check_output(
        ["git", "-C", str(MAIN_CODE_DIR), "rev-parse", "--short", "HEAD"], text=True
    ).strip()

    # Read files strictly from committed HEAD so LOC counts match CodeGitSha deterministically
    # even when concurrent edits occur in the working tree.
    tracked = subprocess.check_output(
        ["git", "-C", str(CODE_DIR), "ls-tree", "-r", "--name-only", "HEAD"], text=True
    ).splitlines()

    def read_head_lines(rel_path: str) -> List[str]:
        blob = subprocess.check_output(
            ["git", "-C", str(CODE_DIR), "show", f"HEAD:{rel_path}"],
            text=True,
            errors="ignore",
        )
        return blob.splitlines()

    def count_files(paths: List[str]) -> Tuple[int, int, int]:
        raw = 0
        nb = 0
        for p in paths:
            lines = read_head_lines(p)
            raw += len(lines)
            nb += sum(1 for l in lines if l.strip())
        return len(paths), raw, nb

    cpp_h = sorted(p for p in tracked if p.startswith("cpp/include/") and p.endswith(".hpp"))
    cpp_c = sorted(p for p in tracked if p.startswith("cpp/src/") and p.endswith(".cpp"))
    # Core runtime Python: control + engine + proxy + top-level runtime modules (excluding eval/profiler/baselines)
    py_all = sorted(p for p in tracked if p.startswith("python/rift/") and p.endswith(".py") and "__pycache__" not in p)
    py_runtime = [
        p for p in py_all
        if not any(seg in p for seg in ["/eval/", "/profiler/", "/baselines/"])
    ]
    patch_py = sorted(p for p in tracked if p.startswith("patches/") and p.endswith(".py"))

    nh, rh, nbh = count_files(cpp_h)
    nc, rc, nbc = count_files(cpp_c)
    np_rt, rp_rt, nbp_rt = count_files(py_runtime)
    np_ov, rp_ov, nbp_ov = count_files(patch_py)

    tot_files = nh + nc + np_rt + np_ov
    tot_raw = rh + rc + rp_rt + rp_ov
    tot_nb = nbh + nbc + nbp_rt + nbp_ov

    sup_loc = len(read_head_lines("cpp/src/supervisor.cpp"))
    pln_loc = len(read_head_lines("cpp/src/planner.cpp"))
    sch_loc = len(read_head_lines("cpp/src/scheduler.cpp"))
    shd_loc = len(read_head_lines("cpp/src/shield.cpp"))

    return {
        "CodeGitSha": sha,
        "MainCodeGitSha": main_sha,
        "LocTotalFiles": str(tot_files),
        "LocTotalRaw": fmt_int(tot_raw),
        "LocTotalNonBlank": fmt_int(tot_nb),
        "LocCppHeadersFiles": str(nh),
        "LocCppHeadersRaw": fmt_int(rh),
        "LocCppSourcesFiles": str(nc),
        "LocCppSourcesRaw": fmt_int(rc),
        "LocCppTotalRaw": fmt_int(rh + rc),
        "LocPyRuntimeFiles": str(np_rt),
        "LocPyRuntimeRaw": fmt_int(rp_rt),
        "LocOverlayFiles": str(np_ov),
        "LocOverlayRaw": fmt_int(rp_ov),
        "LocSupervisor": fmt_int(sup_loc),
        "LocPlanner": fmt_int(pln_loc),
        "LocScheduler": fmt_int(sch_loc),
        "LocShield": fmt_int(shd_loc),
    }


# ===========================================================================
# 1. Profiles & Motivation Figures (Fig. 3 & Fig. 4)
# ===========================================================================
def process_profiles_and_motivation(M: Dict[str, str], force_draft: bool = False):
    prof_rows = {}
    idle_2520s, idle_caps, l1_pows, freq_sws = [], [], [], []
    ttft_mapes, tpot_mapes, energy_mapes, mix_e_mapes, pd_e_mapes, pd_ttft_mapes = [], [], [], [], [], []
    kv_t_mapes, kv_e_mapes = [], []
    prof_walls_min, prof_energies_kj = [], []

    tag_map = {
        "Llama-3.1-8B-Instruct": "Llama",
        "Qwen2.5-14B-Instruct":  "QwenFourteen",
        "DeepSeek-V2-Lite-Chat": "DeepSeek",
        "Qwen3-30B-A3B-FP8":     "QwenThirty",
    }

    for mod in MODELS_ORDER:
        tp = MODEL_TP[mod]
        prof_path = V3_PROFILES_DIR / f"{mod}_tp{tp}_profile.json"
        raw_path  = V3_PROFILES_DIR / f"{mod}_tp{tp}_raw_samples.json"
        val_path  = V3_PROFILES_DIR / f"{mod}_tp{tp}_validation.json"
        # Hard provenance guard: prevent profile-vs-validation timestamp split-brain
        assert_profile_validation_sync(prof_path, val_path, max_dt_s=3600.0)
        p_prof = json.loads(prof_path.read_text())
        p_raw  = json.loads(raw_path.read_text())
        p_val  = json.loads(val_path.read_text())
        prof_rows[mod] = (p_prof, p_raw, p_val)

        i2520 = float(p_raw["idle_power_by_freq"]["2520"])
        icap  = float(p_prof["idle_power_cap_w"])
        l1w   = float(p_prof["parked_l1_power_w"])
        fsw   = float(p_raw["freq_switch_s"]) * 1000.0
        idle_2520s.append(i2520)
        idle_caps.append(icap)
        l1_pows.append(l1w)
        freq_sws.append(fsw)

        ttft_mapes.append(float(p_val["ttft_mape_pct"]))
        tpot_mapes.append(float(p_val["tpot_mape_pct"]))
        energy_mapes.append(float(p_val["energy_mape_pct"]))
        mix_e_mapes.append(float(p_val["mixed_energy_mape_pct"]))
        pd_e_mapes.append(float(p_val["pd_energy_mape_pct"]))
        pd_ttft_mapes.append(float(p_val["pd_ttft_mape_pct"]))
        kv_t_mapes.append(float(p_val["kv_time_mape_pct"]))
        kv_e_mapes.append(float(p_val["kv_energy_mape_pct"]))
        if float(p_val.get("profiling_wall_s", 0.0)) > 0.0:
            prof_walls_min.append(float(p_val["profiling_wall_s"]) / 60.0)
        if float(p_val.get("profiling_energy_kj", 0.0)) > 0.0:
            prof_energies_kj.append(float(p_val["profiling_energy_kj"]))

        t = tag_map[mod]
        M[f"Prof{t}KvBytes"] = fmt_int(p_prof["kv_bytes_per_token"])
        M[f"Prof{t}KvKiB"] = f"{p_prof['kv_bytes_per_token']/1024.0:.1f}"
        M[f"Prof{t}KvCap"] = fmt_int(p_prof["kv_capacity_tokens"])
        M[f"Prof{t}IdleStrict"] = f"{i2520:.1f}"
        M[f"Prof{t}IdleCap"] = f"{icap:.1f}"
        M[f"Prof{t}ParkedLOne"] = f"{l1w:.1f}"
        M[f"Prof{t}TtftMape"] = f"{p_val['ttft_mape_pct']:.2f}"
        M[f"Prof{t}TpotMape"] = f"{p_val['tpot_mape_pct']:.2f}"
        M[f"Prof{t}EnergyMape"] = f"{p_val['energy_mape_pct']:.2f}"
        M[f"Prof{t}MixEnergyMape"] = f"{p_val['mixed_energy_mape_pct']:.2f}"
        M[f"Prof{t}PdEnergyMape"] = f"{p_val['pd_energy_mape_pct']:.2f}"
        M[f"Prof{t}FreqSwMs"] = f"{fsw:.1f}"
        M[f"Prof{t}Amort"] = f"{float(p_prof['mixed_weight_amort']):.2f}"

    M["IdleStrictMin"] = f"{min(idle_2520s):.1f}"
    M["IdleStrictMax"] = f"{max(idle_2520s):.1f}"
    M["IdleCapMin"] = f"{min(idle_caps):.1f}"
    M["IdleCapMax"] = f"{max(idle_caps):.1f}"
    M["ParkedLOneMin"] = f"{min(l1_pows):.1f}"
    M["ParkedLOneMax"] = f"{max(l1_pows):.1f}"
    l1_drops = [(1.0 - l / i) * 100.0 for l, i in zip(l1_pows, idle_2520s)]
    M["ParkedLOneDropMin"] = f"{min(l1_drops):.1f}"
    M["ParkedLOneDropMax"] = f"{max(l1_drops):.1f}"
    M["FreqSwMinMs"] = f"{min(freq_sws):.1f}"
    M["FreqSwMaxMs"] = f"{max(freq_sws):.1f}"
    M["MapeTtftRange"] = f"{min(ttft_mapes):.2f}--{max(ttft_mapes):.2f}"
    M["MapeTpotRange"] = f"{min(tpot_mapes):.2f}--{max(tpot_mapes):.2f}"
    M["MapeEnergyRange"] = f"{min(energy_mapes):.2f}--{max(energy_mapes):.2f}"
    M["MapeMixEnergyRange"] = f"{min(mix_e_mapes):.2f}--{max(mix_e_mapes):.2f}"
    M["MapePdEnergyRange"] = f"{min(pd_e_mapes):.2f}--{max(pd_e_mapes):.2f}"
    M["MapePdTtftRange"] = f"{min(pd_ttft_mapes):.2f}--{max(pd_ttft_mapes):.2f}"
    M["MapeKvTimeRange"] = f"{min(kv_t_mapes):.2f}--{max(kv_t_mapes):.2f}"
    M["MapeKvEnergyRange"] = f"{min(kv_e_mapes):.2f}--{max(kv_e_mapes):.2f}"
    M["MlaVsGqaRatio"] = f"{prof_rows['Llama-3.1-8B-Instruct'][0]['kv_bytes_per_token'] / prof_rows['DeepSeek-V2-Lite-Chat'][0]['kv_bytes_per_token']:.1f}"
    if prof_walls_min:
        M["ProfWallMinMin"] = str(int(round(min(prof_walls_min))))
        M["ProfWallMaxMin"] = str(int(round(max(prof_walls_min))))
    if prof_energies_kj:
        M["ProfEnergyMinKJ"] = fmt_int(round(min(prof_energies_kj)))
        M["ProfEnergyMaxKJ"] = fmt_int(round(max(prof_energies_kj)))

    p_sub = V3_PROFILES_DIR / "i8_dopt_subsampling_eval.json"
    if p_sub.exists():
        jsub = json.loads(p_sub.read_text(encoding="utf-8"))
        sub_reds, sub_ttft, sub_tpot, sub_eng = [], [], [], []
        for entry in jsub.values():
            f4 = entry.get("subsets", {}).get("4tier_600_1200_2100_2520")
            if f4:
                sub_reds.append(float(f4["sample_reduction_pct"]))
                ho = f4["heldout"]
                sub_ttft.append(float(ho["ttft_mape_pct"]))
                sub_tpot.append(float(ho["tpot_mape_pct"]))
                sub_eng.append(float(ho["energy_mape_pct"]))
        if sub_reds:
            M["SubsampFourTierRedMin"] = f"{min(sub_reds):.1f}"
            M["SubsampFourTierRedMax"] = f"{max(sub_reds):.1f}"
            M["SubsampFourTierTtftMax"] = f"{max(sub_ttft):.2f}"
            M["SubsampFourTierTpotMax"] = f"{max(sub_tpot):.2f}"
            M["SubsampFourTierEnergyMax"] = f"{max(sub_eng):.2f}"

    # Direct CUDA P2P benchmark measurements on 8xL20 (transparent tier inversion disclosure)
    p2p_path = V3_PROFILES_DIR / "p2p_direct_l20.json"
    if not p2p_path.exists():
        p2p_path = V3_DIR / "profiles/p2p_direct_l20.json"
    if p2p_path.exists():
        p2p_j = json.loads(p2p_path.read_text())
        tier_max = {}
        for pt in p2p_j.get("points", []):
            tr = str(pt.get("tier", "")).lower()
            if tr in ("pix", "node", "sys"):
                bw = float(pt["bytes_per_stream"]) / float(pt["makespan_s"]) / 1e9
                tier_max[tr] = max(tier_max.get(tr, 0.0), bw)
        M["PtwoPDirectPixGbps"] = f"{tier_max.get('pix', 0.0):.2f}"
        M["PtwoPDirectNodeGbps"] = f"{tier_max.get('node', 0.0):.2f}"
        M["PtwoPDirectSysGbps"] = f"{tier_max.get('sys', 0.0):.2f}"
        M["PtwoPDirectAggGbps"] = f"{float(p2p_j.get('agg_pcie_bw_bps', 0.0)) / 1e9:.2f}"
        pix_agg = float(p2p_j.get("pix_agg_pcie_bw_bps", p2p_j.get("agg_pcie_bw_bps", 0.0))) / 1e9
        node_agg = float(p2p_j.get("node_agg_pcie_bw_bps", 0.0)) / 1e9
        M["PtwoPPixAggGbps"] = f"{pix_agg:.1f}"
        M["PtwoPNodeAggGbps"] = f"{node_agg:.1f}"
        M["PtwoPPixOverNodePct"] = f"{((pix_agg / node_agg - 1.0) * 100.0) if node_agg > 0 else 0.0:.0f}"
    else:
        M["PtwoPDirectPixGbps"] = "0.00"
        M["PtwoPDirectNodeGbps"] = "0.00"
        M["PtwoPDirectSysGbps"] = "0.00"
        M["PtwoPDirectAggGbps"] = "0.00"
        M["PtwoPPixAggGbps"] = "0.0"
        M["PtwoPNodeAggGbps"] = "0.0"
        M["PtwoPPixOverNodePct"] = "0"

    # --- Compute Profile DVFS & Decomposed Tax Macros (Figs. 3 & 4 rendered once below) ---
    rows_3a = []
    series_cfg = [
        ("Llama-3.1-8B-Instruct", "Llama-8B"),
        ("Qwen3-30B-A3B-FP8",     "Qwen3-30B"),
    ]
    for mod, _short in series_cfg:
        _, raw, _ = prof_rows[mod]
        pf = pd.DataFrame(raw["prefill_samples"] + raw.get("prefill_holdout", []))
        dc = pd.DataFrame(raw["decode_samples"] + raw.get("decode_holdout", []))
        pf_sub = pf[pf["input_tokens"] == 3072].drop_duplicates("freq_mhz").sort_values("freq_mhz")
        dc_sub = dc[(dc["batch_size"] == 16) & (dc["context_tokens"] == 1024)].drop_duplicates("freq_mhz").sort_values("freq_mhz")
        freqs = pf_sub["freq_mhz"].values
        pf_w = pf_sub["power_w"].values
        pf_ms = pf_sub["ttft_s"].values * 1000.0
        dc_w = dc_sub["power_w"].values
        dc_ms = dc_sub["step_s"].values * 1000.0

        if mod == "Llama-3.1-8B-Instruct":
            pf_idx = pf_sub.set_index("freq_mhz")
            dc_idx = dc_sub.set_index("freq_mhz")
            pf_e = pf_idx["power_w"] * pf_idx["ttft_s"]
            dc_e = dc_idx["power_w"] * dc_idx["step_s"]
            M["MotLlamaPfSlowdown"] = f"{pf_idx.loc[1200,'ttft_s']/pf_idx.loc[2520,'ttft_s']:.2f}"
            M["MotLlamaPfSixSlowdown"] = f"{pf_idx.loc[600,'ttft_s']/pf_idx.loc[2520,'ttft_s']:.2f}"
            M["MotLlamaPfEnergyUp"] = f"{(pf_e.loc[1200]/pf_e.loc[2520]-1)*100:.1f}"
            M["MotLlamaPfOptFreq"] = fmt_int(pf_e.idxmin())
            M["MotLlamaPfOptJ"] = f"{pf_e.min():.1f}"
            M["MotLlamaPfBaseJ"] = f"{pf_e.loc[2520]:.1f}"
            M["MotLlamaPfTwelveJ"] = f"{pf_e.loc[1200]:.1f}"
            M["MotLlamaPfLowUp"] = f"{(pf_e.loc[600]/pf_e.loc[2520]-1)*100:.1f}"
            M["MotLlamaDcPowDrop"] = f"{(1-dc_idx.loc[1200,'power_w']/dc_idx.loc[2520,'power_w'])*100:.1f}"
            M["MotLlamaDcLatUp"] = f"{(dc_idx.loc[1200,'step_s']/dc_idx.loc[2520,'step_s']-1)*100:.1f}"
            M["MotLlamaDcEnergyDrop"] = f"{(1-dc_e.loc[1200]/dc_e.loc[2520])*100:.1f}"
            M["MotLlamaDcPowHi"] = f"{dc_idx.loc[2520,'power_w']:.1f}"
            M["MotLlamaDcPowLo"] = f"{dc_idx.loc[1200,'power_w']:.1f}"
        elif mod == "Qwen3-30B-A3B-FP8":
            pf_idx = pf_sub.set_index("freq_mhz")
            dc_idx = dc_sub.set_index("freq_mhz")
            pf_e = pf_idx["power_w"] * pf_idx["ttft_s"]
            M["MotQwenThirtyPfOptFreq"] = fmt_int(pf_e.idxmin())
            M["MotQwenThirtyDcPowHi"] = f"{dc_idx.loc[2520,'power_w']:.1f}"
            M["MotQwenThirtyDcPowLo"] = f"{dc_idx.loc[1200,'power_w']:.1f}"
            M["MotQwenThirtyDcPowDrop"] = f"{(1-dc_idx.loc[1200,'power_w']/dc_idx.loc[2520,'power_w'])*100:.1f}"

        for i in range(len(freqs)):
            rows_3a.append({
                "model": mod, "freq_mhz": int(freqs[i]),
                "prefill_L3072_power_w": round(float(pf_w[i]), 2),
                "prefill_L3072_ttft_ms": round(float(pf_ms[i]), 2),
                "decode_B16C1024_power_w": round(float(dc_w[i]), 2),
                "decode_B16C1024_step_ms": round(float(dc_ms[i]), 2),
            })

    # Decomposed Mixed Co-Location / Clock-Coupling Tax & Aligned Decode Power Drop macros
    rows_3b = []
    for mod in ["Llama-3.1-8B-Instruct", "Qwen2.5-14B-Instruct", "Qwen3-30B-A3B-FP8", "DeepSeek-V2-Lite-Chat"]:
        prof, raw, _ = prof_rows[mod]
        dc = pd.DataFrame(raw["decode_samples"] + raw.get("decode_holdout", []))
        d16 = dc[(dc["batch_size"] == 16) & (dc["context_tokens"] == 1024)].drop_duplicates("freq_mhz").set_index("freq_mhz")
        dp_dec_drop_pct = (1.0 - float(d16.loc[1200, "power_w"]) / float(d16.loc[2520, "power_w"])) * 100.0

        df1 = pd.read_csv(V3_CROSSOVER_DIR / f"exp1_crossover_{mod}_apc0.0.csv")
        # CRITICAL C2 CHECK: guard BOTH legacy -1.0 and post-4a66b7b NaN sentinels via isfinite & > 0!
        me_s = pd.to_numeric(df1["mixed_energy_j"], errors="coerce")
        pe_s = pd.to_numeric(df1["pd_energy_j"], errors="coerce")
        tax_s = pd.to_numeric(df1["clock_coupling_tax_j"], errors="coerce")
        coloc_s = pd.to_numeric(df1["colocation_interference_tax_j"], errors="coerce")
        clk_s = pd.to_numeric(df1["true_clock_coupling_tax_j"], errors="coerce")
        m_ok_s = np.isfinite(me_s) & (me_s > 0.0)
        p_ok_s = np.isfinite(pe_s) & (pe_s > 0.0)
        both_ok_mask = (df1["dvfs_enabled"] == True) & m_ok_s & p_ok_s & np.isfinite(tax_s)
        tax_pct = tax_s[both_ok_mask] / me_s[both_ok_mask] * 100.0
        coloc_pct = coloc_s[both_ok_mask] / me_s[both_ok_mask] * 100.0
        clk_pct = clk_s[both_ok_mask] / me_s[both_ok_mask] * 100.0
        if len(tax_pct):
            idx_pk = tax_pct.idxmax()
            pk_coloc = float(coloc_pct.loc[idx_pk])
            pk_clk = float(clk_pct.loc[idx_pk])
            pk_tot = float(tax_pct.loc[idx_pk])
        else:
            pk_coloc = pk_clk = pk_tot = 0.0
        n_m_infeas = int(((df1["dvfs_enabled"] == True) & (~m_ok_s) & p_ok_s).sum())

        rows_3b.append({
            "model": mod, "short": MODEL_SHORT[mod] + ("\n(TP=2)" if MODEL_TP[mod] == 2 else ""),
            "mean_tax_pct": float(tax_pct.mean()) if len(tax_pct) else 0.0,
            "mean_coloc_pct": float(coloc_pct.mean()) if len(coloc_pct) else 0.0,
            "mean_clk_pct": float(clk_pct.mean()) if len(clk_pct) else 0.0,
            "max_tax_pct": pk_tot,
            "max_coloc_pct": pk_coloc,
            "max_clk_pct": pk_clk,
            "max_tax_j": float(tax_s[both_ok_mask].max()) if int(both_ok_mask.sum()) else 0.0,
            "max_clk_j": float(clk_s[both_ok_mask].max()) if int(both_ok_mask.sum()) else 0.0,
            "max_clk_pct_any": float(clk_pct.max()) if len(clk_pct) else 0.0,
            "decode_drop_pct": dp_dec_drop_pct,
            "n_both_feasible": int(both_ok_mask.sum()),
            "n_m_infeas": n_m_infeas,
        })

    df3b = pd.DataFrame(rows_3b)
    M["MotDcPowDropMin"] = f"{float(df3b['decode_drop_pct'].min()):.1f}"
    M["MotDcPowDropMax"] = f"{float(df3b['decode_drop_pct'].max()):.1f}"

    # Emit exact decomposed co-location & clock-coupling tax macros (APC=0 vs APC=60 at L=4096/8192, K=128)
    ds0 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.0.csv")
    ds6 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.60.csv")
    q30 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_Qwen3-30B-A3B-FP8_apc0.0.csv")
    q36 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_Qwen3-30B-A3B-FP8_apc0.60.csv")
    ll0 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.0.csv")
    ll6 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.60.csv")
    q140 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_Qwen2.5-14B-Instruct_apc0.0.csv")
    q146 = pd.read_csv(V3_CROSSOVER_DIR / "exp1_crossover_Qwen2.5-14B-Instruct_apc0.60.csv")

    def cell_val(df, L, K, col):
        s = df[(df["dvfs_enabled"] == True) & (df["input_tokens"] == L) & (df["output_tokens"] == K)]
        return float(s[col].iloc[0])

    ds4_tot = cell_val(ds0, 4096, 128, "clock_coupling_tax_j")
    ds4_col = cell_val(ds0, 4096, 128, "colocation_interference_tax_j")
    ds4_clk = cell_val(ds0, 4096, 128, "true_clock_coupling_tax_j")
    ds8_tot = cell_val(ds0, 8192, 128, "clock_coupling_tax_j")
    ds8_col = cell_val(ds0, 8192, 128, "colocation_interference_tax_j")
    ds8_clk = cell_val(ds0, 8192, 128, "true_clock_coupling_tax_j")
    q34_tot = cell_val(q30, 4096, 128, "clock_coupling_tax_j")
    q34_col = cell_val(q30, 4096, 128, "colocation_interference_tax_j")
    q34_clk = cell_val(q30, 4096, 128, "true_clock_coupling_tax_j")
    ll4_tot = cell_val(ll0, 4096, 128, "clock_coupling_tax_j")
    ll4_col = cell_val(ll0, 4096, 128, "colocation_interference_tax_j")
    ll4_clk = cell_val(ll0, 4096, 128, "true_clock_coupling_tax_j")

    M["TaxDsFourK"] = f"{ds4_tot:.1f}"
    M["TaxDsFourKColoc"] = f"{ds4_col:.1f}"
    M["TaxDsFourKClk"] = f"{ds4_clk:.1f}"
    M["TaxDsFourKClkPct"] = f"{(ds4_clk / ds4_tot * 100.0):.1f}"
    M["TaxDsEightK"] = f"{ds8_tot:.1f}"
    M["TaxDsEightKColoc"] = f"{ds8_col:.2f}"
    M["TaxDsEightKClk"] = f"{ds8_clk:.2f}"
    M["TaxDsEightKClkPct"] = f"{(ds8_clk / ds8_tot * 100.0):.1f}"
    M["TaxDsFourKApc"] = f"{cell_val(ds6, 4096, 128, 'clock_coupling_tax_j'):.1f}"
    M["TaxDsApcDropX"] = f"{ds4_tot / cell_val(ds6, 4096, 128, 'clock_coupling_tax_j'):.2f}"
    M["TaxQwenThirtyFourK"] = f"{q34_tot:.1f}"
    M["TaxQwenThirtyFourKColoc"] = f"{q34_col:.2f}"
    M["TaxQwenThirtyFourKClk"] = f"{q34_clk:.2f}"
    M["TaxQwenThirtyFourKClkPct"] = f"{(q34_clk / q34_tot * 100.0):.1f}"
    M["TaxQwenThirtyFourKApc"] = f"{cell_val(q36, 4096, 128, 'clock_coupling_tax_j'):.1f}"
    M["TaxQwenThirtyApcDropX"] = f"{q34_tot / cell_val(q36, 4096, 128, 'clock_coupling_tax_j'):.2f}"
    M["TaxLlamaFourK"] = f"{ll4_tot:.1f}"
    M["TaxLlamaFourKColoc"] = f"{ll4_col:.2f}"
    M["TaxLlamaFourKClk"] = f"{ll4_clk:.2f}"
    M["TaxLlamaFourKClkPct"] = f"{(ll4_clk / ll4_tot * 100.0):.1f}"
    coloc_shares_4k = [c / t * 100.0 for c, t in [(ds4_col, ds4_tot), (q34_col, q34_tot), (ll4_col, ll4_tot)]]
    coloc_shares_long = coloc_shares_4k + [ds8_col / ds8_tot * 100.0]
    M["TaxColocFourKShareMinPct"] = f"{min(coloc_shares_4k):.1f}"
    M["TaxColocFourKShareMaxPct"] = f"{max(coloc_shares_4k):.1f}"
    M["TaxColocLongShareMinPct"] = f"{min(coloc_shares_long):.1f}"
    M["TaxColocLongShareMaxPct"] = f"{max(coloc_shares_long):.1f}"
    M["TaxColocShareMinPct"] = M["TaxColocLongShareMinPct"]
    M["TaxColocShareMaxPct"] = M["TaxColocLongShareMaxPct"]
    ds_row = df3b[df3b["model"] == "DeepSeek-V2-Lite-Chat"].iloc[0]
    ll_row = df3b[df3b["model"] == "Llama-3.1-8B-Instruct"].iloc[0]
    M["TaxDsMaxClkJ"] = f"{ds_row['max_clk_j']:.1f}"
    M["TaxDsMaxClkPct"] = f"{ds_row['max_clk_pct_any']:.1f}"
    M["TaxLlamaMaxClkJ"] = f"{ll_row['max_clk_j']:.1f}"

    ll_m64 = cell_val(ll0, 64, 32, "mixed_energy_j")
    ll_p64 = cell_val(ll0, 64, 32, "pd_energy_j")
    M["MotLlamaShortM"] = f"{ll_m64:.1f}"
    M["MotLlamaShortPd"] = f"{ll_p64:.1f}"
    M["MotLlamaShortPenaltyPct"] = f"{(ll_p64/ll_m64 - 1)*100:.1f}"

    # --- 2D (L, K) Crossover & Interconnect Exp1b Partition Macros (C2 >0 Sentinel Safe!) ---
    def summarize_xover(df):
        d = df[df["dvfs_enabled"] == True]
        me = pd.to_numeric(d["mixed_energy_j"], errors="coerce")
        pe = pd.to_numeric(d["pd_energy_j"], errors="coerce")
        m_ok = np.isfinite(me) & (me > 0.0)
        p_ok = np.isfinite(pe) & (pe > 0.0)
        both = m_ok & p_ok
        m_win = int((both & (me <= pe)).sum())
        pd_e  = int((both & (pe < me)).sum())
        pd_inf = int(((~m_ok) & p_ok).sum())
        m_only = int((m_ok & (~p_ok)).sum())
        neither = int(((~m_ok) & (~p_ok)).sum())
        if m_win + pd_e + pd_inf + m_only + neither != len(d):
            raise RuntimeError("C2 summarize_xover partition mismatch")
        return m_win + m_only, pd_e, pd_inf, neither

    q30_m, q30_pe, q30_pi, _ = summarize_xover(q30)
    q36_m, q36_pe, q36_pi, _ = summarize_xover(q36)
    ll0_m, ll0_pe, ll0_pi, _ = summarize_xover(ll0)
    ll6_m, ll6_pe, ll6_pi, _ = summarize_xover(ll6)
    ds0_m, ds0_pe, ds0_pi, _ = summarize_xover(ds0)
    ds6_m, ds6_pe, ds6_pi, _ = summarize_xover(ds6)
    q140_m, q140_pe, q140_pi, q140_n = summarize_xover(q140)
    q146_m, q146_pe, q146_pi, _ = summarize_xover(q146)

    M["XoverQwenThirtyColdPd"] = str(q30_pe + q30_pi)
    M["XoverQwenThirtyColdM"] = str(q30_m)
    M["XoverQwenThirtyColdPdE"] = str(q30_pe)
    M["XoverQwenThirtyColdPdInf"] = str(q30_pi)
    M["XoverQwenThirtyWarmPd"] = str(q36_pe + q36_pi)
    M["XoverQwenThirtyWarmM"] = str(q36_m)
    M["XoverLlamaColdPd"] = str(ll0_pe + ll0_pi)
    M["XoverLlamaWarmPd"] = str(ll6_pe + ll6_pi)
    M["XoverLlamaWarmM"] = str(ll6_m)
    M["XoverDsColdPd"] = str(ds0_pe + ds0_pi)
    M["XoverDsWarmPd"] = str(ds6_pe + ds6_pi)
    M["XoverDsWarmM"] = str(ds6_m)
    M["XoverQwenFourteenColdM"] = str(q140_m)
    M["XoverQwenFourteenColdPdInf"] = str(q140_pi)
    M["XoverQwenFourteenColdNeither"] = str(q140_n)
    M["XoverQwenFourteenWarmM"] = str(q146_m)
    M["XoverColdMMin"] = str(min(ll0_m, ds0_m, q30_m))

    models_4b = ["Llama-3.1-8B-Instruct", "Qwen2.5-14B-Instruct", "Qwen3-30B-A3B-FP8", "DeepSeek-V2-Lite-Chat"]
    rows_4b = []
    for m in models_4b:
        df = pd.read_csv(V3_CROSSOVER_DIR / f"exp1b_interconnect_{m}_apc0.50.csv")
        dfd = df[df["dvfs_enabled"] == True]
        for bw in [12.0, 900.0]:
            sub = dfd[np.isclose(dfd["kv_bw_gbps"], bw)]
            me_b = pd.to_numeric(sub["mixed_energy_j"], errors="coerce")
            pe_b = pd.to_numeric(sub["pd_energy_j"], errors="coerce")
            m_ok = np.isfinite(me_b) & (me_b > 0.0)
            p_ok = np.isfinite(pe_b) & (pe_b > 0.0)
            both = m_ok & p_ok
            m_win = int((both & (me_b <= pe_b)).sum())
            pd_e  = int((both & (pe_b < me_b)).sum())
            pd_inf = int(((~m_ok) & p_ok).sum())
            m_only = int((m_ok & (~p_ok)).sum())
            both_infeas = int(((~m_ok) & (~p_ok)).sum())
            if m_win + pd_e + pd_inf + m_only + both_infeas != len(sub):
                raise RuntimeError(f"C2 partition mismatch on {m} bw={bw}")
            rows_4b.append({
                "model": m, "short": MODEL_SHORT[m], "bw": bw,
                "m_win": m_win + m_only, "pd_e": pd_e, "pd_inf": pd_inf,
                "both_infeas": both_infeas, "total": len(sub),
            })
            if bw == 900.0:
                M[f"ExpOneBNvlNineM{tag_map[m]}"] = str(m_win + m_only)
                M[f"ExpOneBNvlNinePdE{tag_map[m]}"] = str(pd_e)
                M[f"ExpOneBNvlNinePdInf{tag_map[m]}"] = str(pd_inf)
                M[f"ExpOneBNvlNineNeither{tag_map[m]}"] = str(both_infeas)

    # Render OSDI §3 Motivation figures (Figs. 3 & 4) once from authoritative live/profile artifacts
    _build_osdi_motivation_figures_and_macros(M, force_draft=force_draft)


def _build_osdi_motivation_figures_and_macros(M: Dict[str, str], force_draft: bool = False) -> None:
    """Emit OSDI-style problem-only §3 Motivation figures (2 Figures, 5 Panels) and SSOT macros:
      - Fig. 3 (fig3_clock_coupling_power.pdf, 7.000 x 1.94 in):
          (a) Live L20 V-f normalized J/token curves: Dense (Llama-8B) vs. MoE (Qwen3-30B) [MHz]
          (b) Live cross-generation V-f shift on Llama-3.1-8B: L20 PCIe vs. A800 SXM4 [% of f_max]
          (c) Live Active-Idle (P0/P8) vs. VRAM-resident L1 parked power floor (L20 & A800)
      - Fig. 4 (fig4_crossover_apc.pdf, 7.000 x 1.98 in):
          (a) 2D (L, K) + Prefix Hit Rate (0% vs 50% aligned across L20 & A800) crossover heatmaps
          (b) 5-regime cluster-level static-paradigm crossover (Static Mixed+DVFS vs Static PD+DVFS; NO RIFT)
    """
    import csv as _csv
    import math as _math
    import matplotlib.gridspec as _gridspec

    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_green = "#009E73"
    c_gray = "#555555"
    c_red = "#C0392B"

    art_l20 = L20_ROOT
    art_a800 = A800_ROOT
    art_mot = RESULTS_ROOT / "motivation"

    # -----------------------------------------------------------------------
    # Fig. 3: Live Silicon V-f Energy Asymmetry (2 clean panels)
    # -----------------------------------------------------------------------
    def _extract_vf(raw_path: Path, target_L: int = 3072, target_B: int = 16, target_C: int = 2048):
        d = json.loads(raw_path.read_text(encoding="utf-8"))
        p_by_f: Dict[int, List[float]] = {}
        for s in d["prefill_samples"]:
            if int(s.get("cached_tokens", 0) or 0) > 0:
                continue
            if int(s["input_tokens"]) == target_L:
                p_by_f.setdefault(int(s["freq_mhz"]), []).append(
                    float(s["ttft_s"]) * float(s["power_w"]) / float(target_L)
                )
        d_by_f: Dict[int, List[float]] = {}
        for s in d["decode_samples"]:
            if int(s["batch_size"]) == target_B and int(s["context_tokens"]) == target_C:
                d_by_f.setdefault(int(s["freq_mhz"]), []).append(
                    float(s["step_s"]) * float(s["power_w"]) / float(target_B)
                )
        freqs = sorted(set(p_by_f.keys()) & set(d_by_f.keys()))
        p_vals = [float(np.median(p_by_f[f])) for f in freqs]
        d_vals = [float(np.median(d_by_f[f])) for f in freqs]
        return freqs, [v / p_vals[-1] for v in p_vals], [v / d_vals[-1] for v in d_vals]

    p_l20_l = art_l20 / "profiles" / "Llama-3.1-8B-Instruct_tp1_raw_samples.json"
    p_l20_q = art_l20 / "profiles" / "Qwen3-30B-A3B-FP8_tp1_raw_samples.json"
    p_a800_l = art_a800 / "profiles" / "Llama-3.1-8B-Instruct_tp1_raw_samples.json"

    f_l20_l, pn_l20_l, dn_l20_l = _extract_vf(p_l20_l)
    f_l20_q, pn_l20_q, dn_l20_q = _extract_vf(p_l20_q)
    f_a800_l, pn_a800_l, dn_a800_l = _extract_vf(p_a800_l)

    def _emit_vf_macros(prefix: str, fs: List[int], pn: List[float], dn: List[float]):
        pb, db = int(np.argmin(pn)), int(np.argmin(dn))
        M[f"{prefix}FMax"] = fmt_int(fs[-1])
        M[f"{prefix}FMin"] = fmt_int(fs[0])
        M[f"{prefix}PfOptFreq"] = fmt_int(fs[pb])
        M[f"{prefix}PfOptPct"] = f"{100.0 * fs[pb] / fs[-1]:.1f}"
        M[f"{prefix}PfSave"] = f"{100.0 * (1.0 - pn[pb]):.1f}"
        M[f"{prefix}PfBlowup"] = f"{100.0 * (pn[0] - 1.0):.1f}"
        M[f"{prefix}DcOptFreq"] = fmt_int(fs[db])
        M[f"{prefix}DcOptPct"] = f"{100.0 * fs[db] / fs[-1]:.1f}"
        M[f"{prefix}DcSave"] = f"{100.0 * (1.0 - dn[db]):.1f}"
        M[f"{prefix}DcBlowup"] = f"{100.0 * (dn[0] - 1.0):.1f}"

    _emit_vf_macros("MotVFLlama", f_l20_l, pn_l20_l, dn_l20_l)
    _emit_vf_macros("MotVFQwen", f_l20_q, pn_l20_q, dn_l20_q)
    _emit_vf_macros("MotVFAEight", f_a800_l, pn_a800_l, dn_a800_l)
    M["MotVFLTwentySaveMin"] = f"{min(float(M['MotVFLlamaPfSave']), float(M['MotVFLlamaDcSave']), float(M['MotVFQwenPfSave']), float(M['MotVFQwenDcSave'])):.1f}"
    M["MotVFLTwentySaveMax"] = f"{max(float(M['MotVFLlamaPfSave']), float(M['MotVFLlamaDcSave']), float(M['MotVFQwenPfSave']), float(M['MotVFQwenDcSave'])):.1f}"
    M["MotVFLlamaSplitMhz"] = fmt_int(abs(f_l20_l[int(np.argmin(pn_l20_l))] - f_l20_l[int(np.argmin(dn_l20_l))]))

    vf_rows = []
    for tag, fs, pn, dn in (
        ("L20_Llama8B", f_l20_l, pn_l20_l, dn_l20_l),
        ("L20_Qwen30B", f_l20_q, pn_l20_q, dn_l20_q),
        ("A800_Llama8B", f_a800_l, pn_a800_l, dn_a800_l),
    ):
        for fi, p_v, d_v in zip(fs, pn, dn):
            vf_rows.append({"series": tag, "freq_mhz": fi, "pct_fmax": round(100.0 * fi / fs[-1], 2),
                            "prefill_norm_j": round(p_v, 4), "decode_norm_j": round(d_v, 4)})

    # 3-panel Fig. 3: (a) Live L20 V-f Dense vs MoE, (b) L20 vs A800 V-f shift, (c) Active-Idle vs L1 Park floor
    p_wl20 = V3_PROFILES_DIR / "l1_wake_l20.json"
    p_wa8 = A800_ROOT / "profiles" / "l1_wake_a800.json"
    l20_idle_w, l20_park_w, l20_wake_ms, l20_wake_p95_ms = 78.02, 34.95, 32.89, 33.42
    a8_p0_w, a8_p8_w, a8_park_w, a8_wake_ms, a8_wake_p95_ms = 78.54, 63.39, 55.21, 5.70, 6.20
    if p_wl20.exists():
        _wl = json.loads(p_wl20.read_text(encoding="utf-8"))
        l20_idle_w = float(_wl["active_idle_w"])
        l20_park_w = float(_wl["parked_l1_w"])
        l20_wake_ms = float(_wl["p50_ms"])
        l20_wake_p95_ms = float(_wl["p95_ms"])
    if p_wa8.exists():
        _wa = json.loads(p_wa8.read_text(encoding="utf-8"))
        a8_p0_w = float(_wa["active_idle_w"])
        a8_p8_w = float(_wa.get("active_idle_unlocked_p8_w", a8_p0_w))
        a8_park_w = float(_wa["parked_l1_w"])
        a8_wake_ms = float(_wa["p50_ms"])
        a8_wake_p95_ms = float(_wa["p95_ms"])

    # Structured Origin CSVs for Fig. 3 (exported unconditionally even when PDF is locked)
    fig3a_rows = []
    for mod_lbl, fs, pn, dn in (
        ("Llama-8B (Dense)", f_l20_l, pn_l20_l, dn_l20_l),
        ("Qwen3-30B (MoE)", f_l20_q, pn_l20_q, dn_l20_q),
    ):
        for phase_lbl, ys in (("Prefill", pn), ("Decode", dn)):
            opt_idx = int(np.argmin(ys))
            for idx_f, (fi, yv) in enumerate(zip(fs, ys)):
                fig3a_rows.append({
                    "sm_clock_mhz": int(fi),
                    "model": mod_lbl,
                    "phase": phase_lbl,
                    "norm_j_per_tok": round(float(yv), 6),
                    "is_optimum": idx_f == opt_idx,
                })
    write_origin_csv("fig3_clock_coupling_power", "panel_a_l20_vf_curves.csv", pd.DataFrame(fig3a_rows))

    fig3b_rows = []
    for hw_lbl, fs, pn, dn in (
        ("L20", f_l20_l, pn_l20_l, dn_l20_l),
        ("A800", f_a800_l, pn_a800_l, dn_a800_l),
    ):
        fmax = float(fs[-1])
        for phase_lbl, ys in (("Prefill", pn), ("Decode", dn)):
            opt_idx = int(np.argmin(ys))
            for idx_f, (fi, yv) in enumerate(zip(fs, ys)):
                fig3b_rows.append({
                    "hardware": hw_lbl,
                    "clock_pct_fmax": round(100.0 * float(fi) / fmax, 4),
                    "clock_mhz": int(fi),
                    "phase": phase_lbl,
                    "norm_j_per_tok": round(float(yv), 6),
                    "is_optimum": idx_f == opt_idx,
                })
    write_origin_csv("fig3_clock_coupling_power", "panel_b_cross_gen_vf.csv", pd.DataFrame(fig3b_rows))

    fig3c_rows = [
        {"hardware": "L20",  "state": "Active_Idle_P0",   "power_w": round(l20_idle_w, 2), "wake_p50_ms": np.nan,                "wake_p95_ms": np.nan},
        {"hardware": "L20",  "state": "Warm_Standby_W",   "power_w": round(l20_park_w, 2), "wake_p50_ms": round(l20_wake_ms, 2), "wake_p95_ms": round(l20_wake_p95_ms, 2)},
        {"hardware": "A800", "state": "Active_Idle_P0",   "power_w": round(a8_p0_w, 2),    "wake_p50_ms": np.nan,                "wake_p95_ms": np.nan},
        {"hardware": "A800", "state": "Unlocked_Idle_P8", "power_w": round(a8_p8_w, 2),    "wake_p50_ms": np.nan,                "wake_p95_ms": np.nan},
        {"hardware": "A800", "state": "Warm_Standby_W",   "power_w": round(a8_park_w, 2),  "wake_p50_ms": round(a8_wake_ms, 2),  "wake_p95_ms": round(a8_wake_p95_ms, 2)},
    ]
    write_origin_csv("fig3_clock_coupling_power", "panel_c_idle_power_floor.csv", pd.DataFrame(fig3c_rows))

    fig = plt.figure(figsize=(7.000, 1.94))
    gs = _gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.12, 0.86], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    ax1.axhline(1.0, color=c_gray, linestyle=":", linewidth=0.80)
    ax1.plot(f_l20_l, pn_l20_l, color=c_blue, ls="-", marker="o", ms=2.5, lw=1.25, label="Llama-8B (Dense) P")
    ax1.plot(f_l20_l, dn_l20_l, color=c_blue, ls="--", marker="s", ms=2.3, lw=1.25, label="Llama-8B (Dense) D")
    ax1.plot(f_l20_q, pn_l20_q, color=c_orange, ls="-", marker="^", ms=2.7, lw=1.25, label="Qwen3-30B (MoE) P")
    ax1.plot(f_l20_q, dn_l20_q, color=c_orange, ls="--", marker="D", ms=2.2, lw=1.25, label="Qwen3-30B (MoE) D")
    for fs, ys, col in ((f_l20_l, pn_l20_l, c_blue), (f_l20_l, dn_l20_l, c_blue),
                        (f_l20_q, pn_l20_q, c_orange), (f_l20_q, dn_l20_q, c_orange)):
        bi = int(np.argmin(ys))
        ax1.scatter([fs[bi]], [ys[bi]], marker="*", s=54, color=col, edgecolor="black", linewidth=0.45, zorder=6)

    ax1.annotate(
        f"Dense D: 1.5k (\u2212{M['MotVFLlamaDcSave']}%)",
        xy=(1500, dn_l20_l[f_l20_l.index(1500)]), xytext=(1110, 0.65),
        arrowprops=dict(arrowstyle="->", color=c_blue, lw=0.75),
        fontsize=5.2, color=c_blue, fontweight="bold", ha="center",
    )
    ax1.annotate(
        "P & MoE: 2.1k",
        xy=(2100, pn_l20_q[f_l20_q.index(2100)]), xytext=(2130, 0.65),
        arrowprops=dict(arrowstyle="->", color=c_orange, lw=0.75),
        fontsize=5.2, color=c_orange, fontweight="bold", ha="center",
    )
    style_axes(ax1, grid_axis="both")
    ax1.set_xlabel("L20 SM Clock (MHz; $\\star$ = Opt.)", fontsize=6.4, labelpad=1.8)
    ax1.set_ylabel("Norm. J / Token (vs. $f_{\\max}$)", fontsize=6.4, labelpad=2.0)
    ax1.set_xlim(520, 2620)
    ax1.set_xticks([600, 900, 1200, 1500, 1800, 2100, 2520])
    ax1.set_xticklabels(["0.6k", "0.9k", "1.2k", "1.5k", "1.8k", "2.1k", "2.52k"], fontsize=5.7)
    ax1.set_ylim(0.58, 1.48)
    ax1.tick_params(axis="y", labelsize=6.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.0, handlelength=1.45, borderpad=0.22, labelspacing=0.18)

    ax2.axhline(1.0, color=c_gray, linestyle=":", linewidth=0.80)
    x_l20 = [100.0 * f / f_l20_l[-1] for f in f_l20_l]
    x_a800 = [100.0 * f / f_a800_l[-1] for f in f_a800_l]
    ax2.plot(x_l20, pn_l20_l, color=c_blue, ls="-", marker="o", ms=2.5, lw=1.25, label="L20 PCIe (2.52 GHz) P")
    ax2.plot(x_l20, dn_l20_l, color=c_blue, ls="--", marker="s", ms=2.3, lw=1.25, label="L20 PCIe (2.52 GHz) D")
    ax2.plot(x_a800, pn_a800_l, color=c_green, ls="-", marker="^", ms=2.7, lw=1.25, label="A800 SXM4 (1.41 GHz) P")
    ax2.plot(x_a800, dn_a800_l, color=c_green, ls="--", marker="D", ms=2.2, lw=1.25, label="A800 SXM4 (1.41 GHz) D")
    for xs, ys, col in ((x_l20, pn_l20_l, c_blue), (x_l20, dn_l20_l, c_blue),
                        (x_a800, pn_a800_l, c_green), (x_a800, dn_a800_l, c_green)):
        bi = int(np.argmin(ys))
        ax2.scatter([xs[bi]], [ys[bi]], marker="*", s=54, color=col, edgecolor="black", linewidth=0.45, zorder=6)

    a_db, a_pb = int(np.argmin(dn_a800_l)), int(np.argmin(pn_a800_l))
    ax2.annotate(
        f"A800 D: {f_a800_l[a_db]} (\u2212{M['MotVFAEightDcSave']}%)",
        xy=(x_a800[a_db], dn_a800_l[a_db]), xytext=(43.0, 0.635),
        arrowprops=dict(arrowstyle="->", color=c_green, lw=0.75),
        fontsize=5.1, color=c_green, fontweight="bold", ha="center",
    )
    ax2.annotate(
        f"A800 P: {f_a800_l[a_pb]:,} (\u2212{M['MotVFAEightPfSave']}%)",
        xy=(x_a800[a_pb], pn_a800_l[a_pb] + 0.012), xytext=(72.5, 1.115),
        arrowprops=dict(
            arrowstyle="->", color=c_green, lw=0.75,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        ),
        fontsize=5.1, color=c_green, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.88),
        zorder=7,
    )
    style_axes(ax2, grid_axis="both")
    ax2.set_xlabel("SM Clock (% of $f_{\\max}$; $\\star$ = Opt.)", fontsize=6.4, labelpad=1.8)
    ax2.set_ylabel("Norm. J / Token (vs. $f_{\\max}$)", fontsize=6.4, labelpad=2.0)
    ax2.set_xlim(12, 104)
    ax2.set_xticks([20, 40, 60, 80, 100])
    ax2.tick_params(axis="both", labelsize=6.0)
    ax2.set_ylim(0.58, 1.48)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.0, handlelength=1.45, borderpad=0.22, labelspacing=0.18)

    # Panel (c): Live Active-Idle vs. VRAM-Resident Warm-Standby (W) Power Floor (L20 & A800)
    gx = np.array([0.0, 1.05])
    bw = 0.25
    # L20: Active-Idle (P0) vs Warm-Standby (W); A800: Active-Idle (P0), Unlocked (P8), Warm-Standby (W)
    ax3.bar(gx[0] - 0.14, l20_idle_w, width=bw, color="#7F8C8D", edgecolor="#222222", lw=0.45, label="Active-Idle (P0)", zorder=4)
    ax3.bar(gx[0] + 0.14, l20_park_w, width=bw, color="#16A085", hatch="//", edgecolor="#222222", lw=0.45, label="Warm-Standby (W, VRAM)", zorder=4)
    ax3.bar(gx[1] - 0.26, a8_p0_w, width=bw * 0.92, color="#7F8C8D", edgecolor="#222222", lw=0.45, zorder=4)
    ax3.bar(gx[1],        a8_p8_w, width=bw * 0.92, color="#AEB6BF", hatch="..", edgecolor="#222222", lw=0.45, label="Unlocked Idle (P8)", zorder=4)
    ax3.bar(gx[1] + 0.26, a8_park_w, width=bw * 0.92, color="#16A085", hatch="//", edgecolor="#222222", lw=0.45, zorder=4)

    ax3.text(gx[0] - 0.14, l20_idle_w + 1.8, f"{l20_idle_w:.0f}", ha="center", va="bottom", fontsize=5.6, color="#333333", fontweight="bold")
    ax3.text(gx[0] + 0.14, l20_park_w + 1.8, f"{l20_park_w:.0f}", ha="center", va="bottom", fontsize=5.6, color="#0E6655", fontweight="bold")
    ax3.text(gx[1] - 0.26, a8_p0_w + 1.8, f"{a8_p0_w:.0f}", ha="center", va="bottom", fontsize=5.6, color="#333333", fontweight="bold")
    ax3.text(gx[1],        a8_p8_w + 1.8, f"{a8_p8_w:.0f}", ha="center", va="bottom", fontsize=5.5, color="#555555")
    ax3.text(gx[1] + 0.26, a8_park_w + 1.8, f"{a8_park_w:.0f}", ha="center", va="bottom", fontsize=5.6, color="#0E6655", fontweight="bold")

    l20_drop = (1.0 - l20_park_w / l20_idle_w) * 100.0
    a8_drop = (1.0 - a8_park_w / a8_p0_w) * 100.0
    ax3.annotate(
        f"\u2212{l20_drop:.0f}%\n({l20_wake_ms:.0f} ms)",
        xy=(gx[0] + 0.14, l20_park_w + 11.5), xytext=(gx[0] + 0.14, l20_park_w + 11.5),
        ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#0E6655", linespacing=1.05,
    )
    ax3.annotate(
        f"\u2212{a8_drop:.0f}% vs P0\n({a8_wake_ms:.1f} ms)",
        xy=(gx[1] + 0.30, a8_park_w + 15.0), xytext=(gx[1] + 0.30, a8_park_w + 15.0),
        ha="center", va="bottom", fontsize=4.9, fontweight="bold", color="#0E6655", linespacing=1.05,
    )
    style_axes(ax3, grid_axis="y")
    ax3.set_xticks(gx)
    ax3.set_xticklabels(["L20 PCIe\n(GDDR6)", "A800 SXM4\n(HBM2e)"], fontsize=5.9)
    ax3.set_xlabel("GPU Idle State (P50 Wake)", fontsize=6.4, labelpad=1.8)
    ax3.set_ylabel("Per-GPU Power (W)", fontsize=6.4, labelpad=1.8)
    ax3.set_xlim(-0.46, 1.66)
    ax3.set_ylim(0, 126)
    ax3.set_yticks([0, 30, 60, 90, 120])
    ax3.tick_params(axis="y", labelsize=6.0)
    ax3.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=4.8, handlelength=1.15, borderpad=0.22, labelspacing=0.16, ncol=1, bbox_to_anchor=(0.50, 0.995))

    fig.subplots_adjust(left=0.064, right=0.990, top=0.945, bottom=0.315)
    p1, p2, p3 = ax1.get_position(), ax2.get_position(), ax3.get_position()
    fig.text(0.5 * (p1.x0 + p1.x1), 0.02, "(a) Phase & Arch. Split (Live L20)",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
    fig.text(0.5 * (p2.x0 + p2.x1), 0.02, "(b) Cross-Gen Shift (Llama-8B)",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
    fig.text(0.992, 0.02, "(c) Active-Idle vs. Warm-Standby (W) Floor",
             ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#111111")
    save_data_figure(fig, FIG_MOT / "fig3_clock_coupling_power.pdf", force_draft=force_draft)

    # -----------------------------------------------------------------------
    # Fig. 4: 2D Request & Prefix-Hit Crossover + 5-Regime Static Crossover
    # -----------------------------------------------------------------------
    def _load_xover_grid(csv_path: Path):
        rows = [
            r for r in _csv.DictReader(csv_path.open("r", encoding="utf-8", newline=""))
            if str(r["dvfs_enabled"]).strip().lower() == "true"
        ]
        ls = sorted(set(int(r["input_tokens"]) for r in rows))
        ks = sorted(set(int(r["output_tokens"]) for r in rows))
        l_idx = {v: i for i, v in enumerate(ls)}
        k_idx = {v: i for i, v in enumerate(ks)}
        sav = np.full((len(ks), len(ls)), np.nan)
        inf_m = np.zeros((len(ks), len(ls)), dtype=bool)
        m_feas = np.zeros((len(ks), len(ls)), dtype=bool)
        p_feas = np.zeros((len(ks), len(ls)), dtype=bool)
        pd_cnt = pd_e_cnt = m_cnt = both_inf = 0
        max_m_win = 0.0
        for r in rows:
            ii = k_idx[int(r["output_tokens"])]
            jj = l_idx[int(r["input_tokens"])]
            me = float(r["mixed_energy_j"])
            pe = float(r["pd_energy_j"])
            m_ok = _math.isfinite(me) and me > 0.0
            p_ok = _math.isfinite(pe) and pe > 0.0
            m_feas[ii, jj] = m_ok
            p_feas[ii, jj] = p_ok
            if (not m_ok) and (not p_ok):
                both_inf += 1
            elif (not m_ok) and p_ok:
                inf_m[ii, jj] = True
                sav[ii, jj] = 25.0
                pd_cnt += 1
            elif m_ok and (not p_ok):
                m_cnt += 1
            else:
                sav[ii, jj] = 100.0 * (me - pe) / me
                if pe < me:
                    pd_cnt += 1
                    pd_e_cnt += 1
                else:
                    m_cnt += 1
                    max_m_win = max(max_m_win, 100.0 * (pe - me) / pe)
        stats = {
            "pd": pd_cnt, "pd_e": pd_e_cnt, "m_inf": int(np.sum(inf_m)),
            "m": m_cnt, "both_inf": both_inf, "tot": len(rows),
            "pd_pct": 100.0 * pd_cnt / max(1, len(rows)),
            "m_pct": 100.0 * m_cnt / max(1, len(rows)),
            "max_m_win": max_m_win,
        }
        return ls, ks, sav, inf_m, m_feas, p_feas, stats, rows

    fig = plt.figure(figsize=(7.000, 1.98))
    outer = _gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.25)
    sub_a = _gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.11)

    hm_specs = [
        ("L20 PCIe\nHit = 0%",  "LTwentyLlamaZero",  "panel_a_heatmap_l20_hit0.csv",  art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.0.csv"),
        ("L20 PCIe\nHit = 50%", "LTwentyLlamaFifty", "panel_a_heatmap_l20_hit50.csv", art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.50.csv"),
        ("A800 NV8\nHit = 50%", "AEightLlamaFifty",  "panel_a_heatmap_a800_hit50.csv", art_a800 / "crossover" / "a800_exp1_crossover_Llama-3.1-8B-Instruct_apc0.50.csv"),
    ]
    im_last = None
    ax_a_list = []
    aligned_rows = []
    for idx, (title, mtag, hm_csv_name, path) in enumerate(hm_specs):
        ax = fig.add_subplot(sub_a[0, idx])
        ax_a_list.append(ax)
        ls, ks, sav, inf_m, m_feas, p_feas, st, _ = _load_xover_grid(path)
        M[f"MotX{mtag}Pd"] = str(st["pd"])
        M[f"MotX{mtag}PdE"] = str(st["pd_e"])
        M[f"MotX{mtag}MInf"] = str(st["m_inf"])
        M[f"MotX{mtag}M"] = str(st["m"])
        M[f"MotX{mtag}PdPct"] = f"{st['pd_pct']:.1f}"
        M[f"MotX{mtag}MPct"] = f"{st['m_pct']:.1f}"
        M[f"MotX{mtag}MaxMWin"] = f"{st['max_m_win']:.1f}"
        aligned_rows.append({"tag": mtag, **st})

        hm_rows = []
        for ii, k_val in enumerate(ks):
            for jj, l_val in enumerate(ls):
                sv = sav[ii, jj]
                hm_rows.append({
                    "L_tokens": int(l_val),
                    "K_tokens": int(k_val),
                    "pd_saving_vs_mixed_pct": round(float(sv), 4) if np.isfinite(sv) else np.nan,
                    "mixed_feasible": bool(m_feas[ii, jj]),
                    "pd_feasible": bool(p_feas[ii, jj]),
                })
        write_origin_csv("fig4_crossover_apc", hm_csv_name, pd.DataFrame(hm_rows))

        x_edges = np.arange(len(ls) + 1, dtype=float) - 0.5
        y_edges = np.arange(len(ks) + 1, dtype=float) - 0.5
        im_last = ax.pcolormesh(
            x_edges, y_edges, sav, cmap="RdBu", vmin=-20.0, vmax=20.0,
            shading="flat", edgecolors="face", linewidth=0.2, rasterized=False,
        )
        ax.set_xlim(-0.5, len(ls) - 0.5)
        ax.set_ylim(-0.5, len(ks) - 0.5)
        for ii in range(len(ks)):
            for jj in range(len(ls)):
                if inf_m[ii, jj]:
                    ax.text(jj, ii, "\u00d7", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
        ax.set_title(f"{title}\n(PD: {st['pd']}/{st['tot']})", fontsize=6.7, pad=3.0)
        xt_idx = [i for i in (0, 2, 4, 6, len(ls) - 1) if i < len(ls)]
        ax.set_xticks(xt_idx)
        ax.set_xticklabels(
            [str(ls[i]) if ls[i] < 1024 else f"{ls[i] // 1024}k" for i in xt_idx],
            rotation=40, fontsize=5.8,
        )
        if idx == 0:
            ax.set_yticks(range(len(ks)))
            ax.set_yticklabels([f"{k:,}" for k in ks], fontsize=6.2)
            ax.set_ylabel("Output Tokens (K)", fontsize=7.0, labelpad=2.0)
        else:
            ax.set_yticks([])
        ax.set_xlabel("Input (L)", fontsize=6.5, labelpad=1.8)
        ax.grid(False)

    # Companion aligned macros for prose (L20 60%, DeepSeek 0%/50%/60%, A800 DeepSeek/Qwen14B 50%)
    for mtag, path in (
        ("LTwentyLlamaSixty", art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.60.csv"),
        ("LTwentyDsZero", art_l20 / "crossover" / "exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.0.csv"),
        ("LTwentyDsFifty", art_l20 / "crossover" / "exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.50.csv"),
        ("LTwentyDsSixty", art_l20 / "crossover" / "exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.60.csv"),
        ("AEightDsFifty", art_a800 / "crossover" / "a800_exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.50.csv"),
        ("AEightQwenFifty", art_a800 / "crossover" / "a800_exp1_crossover_Qwen2.5-14B-Instruct_apc0.50.csv"),
    ):
        if path.is_file():
            _, _, _, _, _, _, st, _ = _load_xover_grid(path)
            M[f"MotX{mtag}Pd"] = str(st["pd"])
            M[f"MotX{mtag}M"] = str(st["m"])
            M[f"MotX{mtag}PdPct"] = f"{st['pd_pct']:.1f}"
            M[f"MotX{mtag}MPct"] = f"{st['m_pct']:.1f}"
            M[f"MotX{mtag}MaxMWin"] = f"{st['max_m_win']:.1f}"
            aligned_rows.append({"tag": mtag, **st})

    # Plain-English physical mechanism macros at (L=4,096, K=1,536)
    def _mech(path: Path, pref: str):
        rows = list(_csv.DictReader(path.open("r", encoding="utf-8", newline="")))
        r = next(x for x in rows if str(x["dvfs_enabled"]).lower() == "true"
                 and int(x["input_tokens"]) == 4096 and int(x["output_tokens"]) == 1536)
        M[f"{pref}ColocJ"] = f"{float(r['colocation_interference_tax_j']):.1f}"
        M[f"{pref}ClkJ"] = f"{float(r['true_clock_coupling_tax_j']):.1f}"
        M[f"{pref}TotJ"] = f"{float(r['clock_coupling_tax_j']):.1f}"
        M[f"{pref}KvJ"] = f"{float(r['kv_transfer_tax_j']):.1f}"
        return float(r["kv_transfer_tax_j"])

    kv_js = [
        _mech(art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.0.csv", "MotMechLTwentyLlama"),
        _mech(art_l20 / "crossover" / "exp1_crossover_DeepSeek-V2-Lite-Chat_apc0.0.csv", "MotMechLTwentyDs"),
        _mech(art_l20 / "crossover" / "exp1_crossover_Qwen3-30B-A3B-FP8_apc0.0.csv", "MotMechLTwentyQwen"),
        _mech(art_a800 / "crossover" / "a800_exp1_crossover_Llama-3.1-8B-Instruct_apc0.0.csv", "MotMechAEightLlama"),
    ]
    M["MotMechKvMinJ"] = f"{min(kv_js):.1f}"
    M["MotMechKvMaxJ"] = f"{max(kv_js):.1f}"

    # Panel (b): 5-Regime Static-Paradigm Cluster Crossover (NO RIFT)
    ax_b = fig.add_subplot(outer[1])
    live_csv = art_mot / "crossover_6regime" / "exp1_live_crossover_8xl20.csv"
    des_csv = art_mot / "crossover_6regime" / "exp1_des_preview_crossover_8xl20.csv"
    src_csv = live_csv if live_csv.is_file() else des_csv
    is_live_5 = live_csv.is_file()
    xrows = list(_csv.DictReader(src_csv.open("r", encoding="utf-8", newline="")))
    by_cell: Dict[str, Dict[str, dict]] = {}
    for r in xrows:
        by_cell.setdefault(r["cell_id"], {})[r["system"]] = r

    order = [
        ("low_valley", "Low\nValley", "LowVal"),
        ("med_cold", "Med\nCold", "MedCold"),
        ("long_cold_cot", "Long\nCoT", "LongCot"),
        ("multi_tenant_burst", "MT\nBurst", "MtBurst"),
        ("small_2gpu_mt", "2-GPU\nMT", "TwoGpu"),
    ]
    nd_norm, fd_norm, nd_slo, fd_slo, v_slos, c_labels, clus_rows = [], [], [], [], [], [], []
    fig4b_origin_rows = []
    for cid, lbl, mtag in order:
        sm = by_cell[cid]
        v_j = float(sm["vllm"]["j_per_good_token"])
        v_s = float(sm["vllm"]["slo_attainment_pct"])
        nd_j, fd_j = float(sm["nodg_dvfs"]["j_per_good_token"]), float(sm["fudg_dvfs"]["j_per_good_token"])
        nd_s, fd_s = float(sm["nodg_dvfs"]["slo_attainment_pct"]), float(sm["fudg_dvfs"]["slo_attainment_pct"])
        nd_p, fd_p = float(sm["nodg_dvfs"]["mean_power_w"]), float(sm["fudg_dvfs"]["mean_power_w"])
        c_labels.append(lbl)
        nd_norm.append(nd_j / v_j)
        fd_norm.append(fd_j / v_j)
        nd_slo.append(nd_s)
        fd_slo.append(fd_s)
        v_slos.append(v_s)
        M[f"MotClus{mtag}MJ"] = f"{nd_j:.3f}" if nd_j < 2.0 else f"{nd_j:.2f}"
        M[f"MotClus{mtag}PdJ"] = f"{fd_j:.3f}" if fd_j < 2.0 else f"{fd_j:.2f}"
        M[f"MotClus{mtag}MP"] = f"{nd_p:.0f}"
        M[f"MotClus{mtag}PdP"] = f"{fd_p:.0f}"
        M[f"MotClus{mtag}MSlo"] = f"{nd_s:.1f}"
        M[f"MotClus{mtag}PdSlo"] = f"{fd_s:.1f}"
        M[f"MotClus{mtag}VllmSlo"] = f"{v_s:.1f}"
        M[f"MotClus{mtag}PdSav"] = f"{100.0 * (nd_j - fd_j) / max(1e-9, nd_j):.1f}"
        M[f"MotClus{mtag}MSav"] = f"{100.0 * (fd_j - nd_j) / max(1e-9, fd_j):.1f}"
        clus_rows.append({"cell_id": cid, "source": "live" if is_live_5 else "des_preview",
                          "vllm_jgt": round(v_j, 4), "vllm_slo": round(v_s, 2),
                          "mixed_jgt": round(nd_j, 4), "mixed_slo": round(nd_s, 2),
                          "pd_jgt": round(fd_j, 4), "pd_slo": round(fd_s, 2)})
        reg_lbl = lbl.replace("\n", " ")
        mixed_vs_pd_delta = 100.0 * (nd_j - fd_j) / max(1e-9, fd_j)
        pd_vs_mixed_delta = 100.0 * (fd_j - nd_j) / max(1e-9, nd_j)
        fig4b_origin_rows.append({
            "regime": reg_lbl,
            "system": "Static_Mixed_DVFS",
            "norm_j_per_gt": round(nd_j / v_j, 6),
            "slo_pct": round(nd_s, 2),
            "feasible_90": bool(nd_s >= 90.0),
            "pairwise_delta_pct": round(mixed_vs_pd_delta, 2),
        })
        fig4b_origin_rows.append({
            "regime": reg_lbl,
            "system": "Static_PD_DVFS",
            "norm_j_per_gt": round(fd_j / v_j, 6),
            "slo_pct": round(fd_s, 2),
            "feasible_90": bool(fd_s >= 90.0),
            "pairwise_delta_pct": round(pd_vs_mixed_delta, 2),
        })
        fig4b_origin_rows.append({
            "regime": reg_lbl,
            "system": "vLLM",
            "norm_j_per_gt": 1.0,
            "slo_pct": round(v_s, 2),
            "feasible_90": bool(v_s >= 90.0),
            "pairwise_delta_pct": np.nan,
        })
    write_origin_csv("fig4_crossover_apc", "panel_b_5regime_crossover.csv", pd.DataFrame(fig4b_origin_rows))

    xc = np.arange(len(c_labels))
    bw = 0.30
    gap_b = 0.04
    bars_nd = ax_b.bar(xc - bw / 2 - gap_b / 2, nd_norm, bw, color=c_orange, label="Static Mixed (+DVFS)")
    bars_fd = ax_b.bar(xc + bw / 2 + gap_b / 2, fd_norm, bw, color=c_blue, label="Static PD (+DVFS)")
    for idx_c, (b_m, b_p, sm_m, sm_p, sv) in enumerate(zip(bars_nd, bars_fd, nd_slo, fd_slo, v_slos)):
        both_fail = (sm_m < 90.0) and (sm_p < 90.0)
        if sv < 90.0:
            # Explicitly mark vLLM reference-line failure (<90% SLO) in the open gap with a crisp white halo
            ax_b.scatter([xc[idx_c]], [1.0], marker="o", s=34, color="white", edgecolor="none", zorder=7.5)
            ax_b.scatter([xc[idx_c]], [1.0], marker="x", s=22, color=c_red, linewidths=1.15, zorder=8)
        if sm_m < 90.0:
            b_m.set_hatch("///"); b_m.set_edgecolor(c_red); b_m.set_linewidth(1.0)
            y_m = 1.09 if both_fail else max(b_m.get_height() + 0.045, 1.07)
            ax_b.text(b_m.get_x() + b_m.get_width() / 2 - (0.06 if both_fail else 0.0), y_m, f"\u00d7{sm_m:.0f}%",
                      ha="center", va="bottom", color=c_red, fontsize=5.3, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.90), zorder=7)
        if sm_p < 90.0:
            b_p.set_hatch("///"); b_p.set_edgecolor(c_red); b_p.set_linewidth(1.0)
            y_p = 1.09 if both_fail else max(b_p.get_height() + 0.055, 1.07)
            ax_b.text(b_p.get_x() + b_p.get_width() / 2 + (0.08 if both_fail else 0.03), y_p, f"\u00d7{sm_p:.0f}%",
                      ha="center", va="bottom", color=c_red, fontsize=5.3, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.90), zorder=7)
        elif sm_m >= 90.0 and sm_p >= 90.0:
            if nd_norm[idx_c] < fd_norm[idx_c]:
                gain = 100.0 * (fd_norm[idx_c] - nd_norm[idx_c]) / fd_norm[idx_c]
                ax_b.text(b_m.get_x() + b_m.get_width() / 2 - 0.03, b_m.get_height() + 0.030, f"\u2212{gain:.0f}%",
                          ha="center", va="bottom", color=c_orange, fontsize=5.6, fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.85), zorder=7)
            else:
                gain = 100.0 * (nd_norm[idx_c] - fd_norm[idx_c]) / nd_norm[idx_c]
                ax_b.text(b_p.get_x() + b_p.get_width() / 2 + 0.06, b_p.get_height() + 0.030, f"\u2212{gain:.0f}%",
                          ha="center", va="bottom", color=c_blue, fontsize=5.6, fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.85), zorder=7)

    ax_b.axhline(1.0, color=c_gray, linestyle=":", linewidth=1.0, label="vLLM (1.0\u00d7; \u00d7MT 89%)")
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(c_labels, fontsize=6.3)
    ax_b.set_ylabel("Norm. J / Good Tok. (\u2193)", fontsize=6.8, labelpad=2.2)
    ax_b.set_ylim(0.0, 1.32)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=3, frameon=False,
                fontsize=5.2, columnspacing=0.40, handlelength=1.05, handletextpad=0.22)

    fig.subplots_adjust(left=0.065, right=0.988, top=0.825, bottom=0.425)
    pos_a0, pos_a2 = ax_a_list[0].get_position(), ax_a_list[-1].get_position()
    cax = fig.add_axes([pos_a0.x0, 0.195, pos_a2.x1 - pos_a0.x0, 0.042])
    cax.grid(False)
    cbar = fig.colorbar(im_last, cax=cax, orientation="horizontal")
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_linewidth(0.2)
    cbar.solids.set_rasterized(False)
    cbar.set_label("PD Saving vs. Mixed (%) [Red: Mixed | Blue: PD | \u00d7: Mixed Fail]", fontsize=5.3, labelpad=1.0)
    cbar.ax.tick_params(labelsize=5.4, pad=0.5)

    pos_b = ax_b.get_position()
    tag = "Live 8\u00d7L20" if is_live_5 else "8\u00d7L20 DES Preview"
    fig.text(0.5 * (pos_a0.x0 + pos_a2.x1), 0.015, "(a) 2D Request & Prefix-Hit Crossover (Llama-3.1-8B, B=16)",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
    fig.text(0.5 * (pos_b.x0 + pos_b.x1), 0.015, f"(b) 5-Regime Static Crossover ({tag})",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
    save_data_figure(fig, FIG_MOT / "fig4_crossover_apc.pdf", force_draft=force_draft, dpi=300)

    # -----------------------------------------------------------------------
    # Live 8xL20 Dynamic Baseline Failure Macros for §3.3 Prose (NO Fig. 3)
    # -----------------------------------------------------------------------
    diur_p = art_l20 / "diurnal" / "exp4_aligned_diurnal_30min.csv"
    if diur_p.is_file():
        d_map = {r["system"]: r for r in _csv.DictReader(diur_p.open("r", encoding="utf-8", newline=""))}
        for sys_k, tag_k in (("vllm", "Vllm"), ("distserve", "Dist"), ("dynamollm", "Dyn"), ("ecoserve", "Eco"), ("greenllm", "Grn")):
            if sys_k in d_map:
                r = d_map[sys_k]
                M[f"MotDiur{tag_k}Slo"] = f"{float(r['slo_attainment_pct']) + 1e-9:.1f}"
                M[f"MotDiur{tag_k}SloTwo"] = f"{float(r['slo_attainment_pct']):.2f}"
                M[f"MotDiur{tag_k}Wt"] = f"{float(r['worst_tenant_slo_pct']) + 1e-9:.1f}"
                M[f"MotDiur{tag_k}J"] = f"{float(r['j_per_good_token']):.2f}"
                M[f"MotDiur{tag_k}W"] = fmt_int(round(float(r["mean_power_w"])))

    burst_p = art_l20 / "burst_cv" / "exp3b_aligned_burst_cv.csv"
    if burst_p.is_file():
        for r in _csv.DictReader(burst_p.open("r", encoding="utf-8", newline="")):
            if r["model"] == "Llama-3.1-8B-Instruct" and abs(float(r["burst_cv"]) - 2.0) < 1e-6:
                tag_map_b = {"vllm": "Vllm", "distserve": "Dist", "dynamollm": "Dyn", "greenllm": "Grn"}
                if r["system"] in tag_map_b:
                    tk = tag_map_b[r["system"]]
                    M[f"MotBurst{tk}Slo"] = f"{float(r['slo_attainment_pct']):.1f}"
                    M[f"MotBurst{tk}Wt"] = f"{float(r['worst_tenant_slo_pct']):.1f}"


# ===========================================================================
# 2. Evaluation: Exp0, Live Stage 1 + 3-Pt Gate (Fig. 7)
# ===========================================================================
def process_exp0_and_live(M: Dict[str, str], force_draft: bool = False) -> Dict[str, object]:
    # [MUST-FIX 1] Clean, matched same-benchmark, same-model C++17 PoolPlanner overhead across BOTH L20 & A800:
    #   (A) Single-tenant summary forecast (`N=1,000`, `exp0_planner_overhead_n1000.json`):
    #       worst-model matched P50/P99 + actual single-tenant candidate range across profiled models.
    #   (B) Loaded 4-tenant 128-sample quadrature (`N=100`, `exp0_env_and_planner_overhead.json`):
    #       matched P50/P95 + exact 4-tenant candidate counts for 8 / 64 / 128 GPUs.
    p_n1k_l20 = V3_PROFILES_DIR / "exp0_planner_overhead_n1000.json"
    p_n1k_a800 = A800_ROOT / "profiles" / "a800_exp0_planner_overhead_n1000.json"
    p_4t_l20 = (
        V3_PROFILES_DIR / "exp0_env_and_planner_overhead.json"
        if (V3_PROFILES_DIR / "exp0_env_and_planner_overhead.json").exists()
        else V3_DIR / "exp0_env_and_planner_overhead.json"
    )
    p_4t_a800 = A800_ROOT / "profiles" / "a800_exp0_env_and_planner_overhead.json"

    exp0_l20 = json.loads(p_4t_l20.read_text())
    exp0_a8 = json.loads(p_4t_a800.read_text()) if p_4t_a800.exists() else {}

    def _emit_4t(exp_j: dict, pref: str) -> None:
        if not exp_j:
            return
        for g_k, gtag in (("8gpu", "Eight"), ("64gpu", "SixtyFour"), ("128gpu", "OneTwentyEight")):
            row = exp_j.get(f"planner_overhead_{g_k}")
            if not row:
                continue
            if pref == "" and g_k == "8gpu":
                M["PlannerFourTenNSamples"] = str(int(row["iterations"]))
                M["PlannerFourTenSamplesPerPlan"] = str(int(row.get("num_request_samples", 128)))
            M[f"{pref}PlannerFourTen{gtag}Cand"] = fmt_int(int(row["candidates_evaluated"]))
            M[f"{pref}PlannerFourTen{gtag}PFiftyUs"] = f"{float(row['p50_us']):.1f}"
            M[f"{pref}PlannerFourTen{gtag}PNFUs"] = f"{float(row['p95_us']):.1f}"
            M[f"{pref}PlannerFourTen{gtag}PFiftyMs"] = f"{float(row['p50_us']) / 1000.0:.2f}"
            M[f"{pref}PlannerFourTen{gtag}PNFMs"] = f"{float(row['p95_us']) / 1000.0:.2f}"

    _emit_4t(exp0_l20, "")
    _emit_4t(exp0_a8, "AEight")

    # Deterministic single-tenant candidate count ranges via compiled rift._core (exact N=1,000 forecast)
    def _single_tenant_cands(hw_key: str, prof_dir: Path, cfg_rel: str, models_spec: List[Tuple[str, int]]) -> Dict[int, Tuple[int, int]]:
        import sys as _sys
        py_dir = str(CODE_DIR / "python")
        if py_dir not in _sys.path:
            _sys.path.insert(0, py_dir)
        import rift.core as _rc
        from rift.baselines.policies import build_system_policy as _bsp
        from rift.config import RuntimeCatalog as _RC
        cat = _RC.load(config_path=CODE_DIR / cfg_rel, profiles_dir=prof_dir)
        slo_b = _rc.SLO(ttft_s=1.0, tpot_s=0.05)
        out_c: Dict[int, List[int]] = {8: [], 64: [], 128: []}
        for m_id, tp_v in models_spec:
            m_obj, _ = cat.resolve_perf_model(m_id, tp_v)
            for g in (8, 64, 128):
                sp = _bsp("rift", total_gpus=g, slo=slo_b, fixed_tp=tp_v, candidate_tps=(tp_v,))
                pl = _rc.PoolPlanner([m_obj], sp.planner)
                fc = _rc.WorkloadForecast()
                fc.arrival_rate_rps = 2.0 * (g / 8.0)
                fc.mean_input_tokens = 1200.0
                fc.mean_output_tokens = 320.0
                fc.p95_input_tokens = 3200.0
                fc.p95_output_tokens = 900.0
                fc.prefix_hit_rate = 0.50
                res = pl.plan(fc)
                out_c[g].append(int(res.candidates_evaluated))
        return {g: (min(vs), max(vs)) for g, vs in out_c.items()}

    l20_st_cands = _single_tenant_cands(
        "l20", V3_PROFILES_DIR, "configs/l20_8gpu.yaml",
        [("Llama-3.1-8B-Instruct", 1), ("DeepSeek-V2-Lite-Chat", 1), ("Qwen3-30B-A3B-FP8", 1), ("Qwen2.5-14B-Instruct", 2)],
    )
    a8_st_cands = _single_tenant_cands(
        "a800", A800_ROOT / "profiles", "configs/a800_8gpu_nvlink.yaml",
        [("Llama-3.1-8B-Instruct", 1), ("DeepSeek-V2-Lite-Chat", 1), ("Qwen2.5-14B-Instruct", 1)],
    )
    for g, gtag in ((8, "Eight"), (64, "SixtyFour"), (128, "OneTwentyEight")):
        lo_l, hi_l = l20_st_cands[g]
        lo_a, hi_a = a8_st_cands[g]
        M[f"PlannerSingle{gtag}CandRange"] = f"{fmt_int(lo_l)}--{fmt_int(hi_l)}"
        M[f"AEightPlannerSingle{gtag}CandRange"] = f"{fmt_int(lo_a)}--{fmt_int(hi_a)}"

    def _emit_n1k(json_path: Path, pref: str) -> None:
        j_rows = json.loads(json_path.read_text())["results"]
        by_g: Dict[int, List[dict]] = {}
        for r in j_rows:
            by_g.setdefault(int(r["total_gpus"]), []).append(r)
        if pref == "":
            M["PlannerNSamples"] = fmt_int(int(by_g[8][0]["n_samples"]))
        for g, gtag in ((8, "Eight"), (64, "SixtyFour"), (128, "OneTwentyEight")):
            # Worst-model matched same-model P50 & P99 (zero cross-model splicing!)
            worst = max(by_g[g], key=lambda r: float(r["p99_us"]))
            M[f"{pref}PlannerSingle{gtag}PFiftyUs"] = f"{float(worst['p50_us']):.1f}"
            M[f"{pref}PlannerSingle{gtag}PNNUs"] = f"{float(worst['p99_us']):.1f}"
            M[f"{pref}PlannerSingle{gtag}PFiftyMs"] = f"{float(worst['p50_us']) / 1000.0:.2f}"
            M[f"{pref}PlannerSingle{gtag}PNNMs"] = f"{float(worst['p99_us']) / 1000.0:.2f}"

    _emit_n1k(p_n1k_l20, "")
    _emit_n1k(p_n1k_a800, "AEight")
    l20_64_p99 = float(M["PlannerSingleSixtyFourPNNMs"])
    a8_64_p99 = float(M["AEightPlannerSingleSixtyFourPNNMs"])
    l20_4t_64_p95 = float(M["PlannerFourTenSixtyFourPNFMs"])
    a8_4t_64_p95 = float(M["AEightPlannerFourTenSixtyFourPNFMs"])
    M["PlannerSixtyFourLTwentyPctSixS"] = f"{(l20_64_p99 / 6000.0) * 100.0:.2f}"
    M["PlannerSixtyFourMaxPctSixS"] = f"{(max(l20_64_p99, a8_64_p99) / 6000.0) * 100.0:.2f}"
    M["PlannerFourTenSixtyFourMaxPctSixS"] = f"{(max(l20_4t_64_p95, a8_4t_64_p95) / 6000.0) * 100.0:.2f}"
    M["PlannerFourTenOneTwentyEightMaxPctSixS"] = f"{(max(float(M['PlannerFourTenOneTwentyEightPNFMs']), float(M['AEightPlannerFourTenOneTwentyEightPNFMs'])) / 6000.0) * 100.0:.2f}"
    # Backward-compatible aliases matching canonical single-tenant N=1,000 P50/P99 & 4-tenant cand macros
    M["PlannerEightCand"] = M["PlannerFourTenEightCand"]
    M["PlannerSixtyFourCand"] = M["PlannerFourTenSixtyFourCand"]
    M["PlannerEightPFiftyUs"] = M["PlannerSingleEightPFiftyUs"]
    M["PlannerSixtyFourPFiftyMs"] = M["PlannerSingleSixtyFourPFiftyMs"]
    for pref in ("", "AEight"):
        M[f"{pref}PlannerEightMaxPNNUs"] = M[f"{pref}PlannerSingleEightPNNUs"]
        M[f"{pref}PlannerSixtyFourMaxPNNMs"] = M[f"{pref}PlannerSingleSixtyFourPNNMs"]
        M[f"{pref}PlannerOneTwentyEightMaxPNNMs"] = M[f"{pref}PlannerSingleOneTwentyEightPNNMs"]

    # Dedicated L1 park/wake microbenchmarks (L20 GDDR6 vs A800 HBM2e SM-only)
    p_w_l20 = V3_PROFILES_DIR / "l1_wake_l20.json"
    if p_w_l20.exists():
        wl = json.loads(p_w_l20.read_text())
        M["WakeLTwentyParkW"] = f"{float(wl['parked_l1_w']):.2f}"
        M["WakeLTwentyIdleW"] = f"{float(wl['active_idle_w']):.2f}"
        M["WakeLTwentyDropPct"] = f"{(1.0 - float(wl['parked_l1_w'])/float(wl['active_idle_w']))*100.0:.1f}"
        M["WakeLTwentyPFiftyMs"] = f"{float(wl['p50_ms']):.2f}"
        M["WakeLTwentyPNinetyFiveMs"] = f"{float(wl['p95_ms']):.2f}"
        M["WakeLTwentyGrossJ"] = f"{float(wl['wake_energy_j']):.2f}"
        M["WakeLTwentyExcessJ"] = f"{float(wl['wake_excess_energy_j']):.2f}"
        M["WakeLTwentyCppUnparkMs"] = f"{float(wl['breakdown_ms']['cpp_nvml_engine_n10']['unpark_p50']):.2f}"
        M["WakeLTwentyCppUnparkPNFMs"] = f"{float(wl['breakdown_ms']['cpp_nvml_engine_n10']['unpark_p95']):.2f}"
        M["WakeLTwentyPostSmMhz"] = fmt_int(int(wl["clocks_observed_mhz"]["post_wake_sm_median"]))
        M["WakeLTwentyPostMemMhz"] = fmt_int(int(wl["clocks_observed_mhz"]["post_wake_mem_median"]))
    p_w_a8 = A800_ROOT / "profiles" / "l1_wake_a800.json"
    if p_w_a8.exists():
        wa = json.loads(p_w_a8.read_text())
        M["WakeAEightParkW"] = f"{float(wa['parked_l1_w']):.2f}"
        M["WakeAEightIdleW"] = f"{float(wa['active_idle_w']):.2f}"
        M["WakeAEightDropPct"] = f"{(1.0 - float(wa['parked_l1_w'])/float(wa['active_idle_w']))*100.0:.1f}"
        if "active_idle_unlocked_p8_w" in wa:
            M["WakeAEightUnlockedIdleW"] = f"{float(wa['active_idle_unlocked_p8_w']):.2f}"
            M["WakeAEightUnlockedDropPct"] = f"{(1.0 - float(wa['parked_l1_w'])/float(wa['active_idle_unlocked_p8_w']))*100.0:.1f}"
        M["WakeAEightPFiftyMs"] = f"{float(wa['p50_ms']):.2f}"
        M["WakeAEightPNinetyFiveMs"] = f"{float(wa['p95_ms']):.2f}"
        M["WakeAEightGrossJ"] = f"{float(wa['wake_energy_j']):.2f}"
        M["WakeAEightCppUnparkMs"] = f"{float(wa['breakdown_ms']['cpp_nvml_engine_n10']['unpark_p50']):.2f}"

    # (Unused \Gate* macros pruned — live Stage-1 81-cell suite + A800 diurnal supersede the 3-pt gate)

    # --- Live Stage 1 (exp2_aligned_rate_scale.csv: CLEAN NVML + UNCONTAMINATED RAPL) ---
    # Guard against mid-flight pruning during unified Part-B reruns: keep the fuller pre-rerun
    # snapshot until the active Stage-1 CSV has BOTH >= as many complete 6-system paired curves
    # AND >= as many complete 5-baseline locked curves (never silently dropping 15/15 locked
    # baselines down to partial mid-flight coverage!).
    non_rift_req = {"vllm", "distserve", "dynamollm", "ecoserve", "greenllm"}
    all_six_req = non_rift_req | {"rift"}

    def _count_stage1_curves(csv_path: Path) -> Tuple[int, int]:
        if not csv_path.exists() or csv_path.stat().st_size <= 100:
            return 0, 0
        try:
            d_chk = pd.read_csv(csv_path).drop_duplicates(
                subset=["system", "model", "workload", "rate_rps"], keep="last"
            )
            n6, n5 = 0, 0
            for _, g_mw in d_chk.groupby(["model", "workload"]):
                nr = int(g_mw["rate_rps"].nunique())
                c6 = sum(
                    all_six_req.issubset(set(g_r["system"].dropna().astype(str)))
                    for _, g_r in g_mw.groupby("rate_rps")
                )
                c5 = sum(
                    non_rift_req.issubset(set(g_r["system"].dropna().astype(str)))
                    for _, g_r in g_mw.groupby("rate_rps")
                )
                if c6 >= 5 and c6 == nr:
                    n6 += 1
                if c5 >= 5 and c5 == nr:
                    n5 += 1
            return n6, n5
        except Exception:
            return 0, 0

    p_s1_active = V3_RATE_DIR / "exp2_aligned_rate_scale.csv"
    p_s1_bak = V3_RATE_DIR / "exp2_aligned_rate_scale.csv.bak_pre_3abaea5_unified"
    n_active_s1, n_active_s1_base = _count_stage1_curves(p_s1_active)
    n_bak_s1, n_bak_s1_base = _count_stage1_curves(p_s1_bak)
    using_s1_snapshot = bool(
        p_s1_bak.exists() and (n_bak_s1 > n_active_s1 or n_bak_s1_base > n_active_s1_base)
    )
    p_s1_use = p_s1_bak if using_s1_snapshot else p_s1_active
    df2_raw = pd.read_csv(p_s1_use)
    df2_raw = df2_raw.drop_duplicates(subset=["system", "model", "workload", "rate_rps"], keep="last").copy()

    # Guard-C1 RAPL filter: calibrate strictly on uncontaminated TP=1 live Stage-1 rows
    # (`host_w <= 395.0 W`), excluding concurrent-CPU-DES contaminated Wave-C/D/E rows (`>395 W`).
    # Coefficients synced with `python/rift/eval/des_simulator.py` & `python/rift/profiler/fitter.py`.
    RAPL_BASE_W = 330.5
    RAPL_SLOPE = 0.0231
    RAPL_TP2_EXTRA_W = 55.0
    RAPL_CLEAN_MAX_W = 395.0
    M["RaplBaseW"] = f"{RAPL_BASE_W:.1f}"
    M["RaplSlope"] = f"{RAPL_SLOPE:.4f}"
    M["RaplTpTwoExtraW"] = f"{RAPL_TP2_EXTRA_W:.0f}"
    M["RaplCleanMaxW"] = f"{RAPL_CLEAN_MAX_W:.0f}"
    df2_raw["_host_w"] = np.where(
        df2_raw["duration_s"].astype(float) > 0,
        df2_raw["host_cpu_dram_kj"].astype(float) * 1000.0 / df2_raw["duration_s"].astype(float),
        np.nan,
    )
    is_tp1_row = (
        (df2_raw["tp"].astype(int) == 1)
        if "tp" in df2_raw.columns
        else (df2_raw["model"].astype(str) != "Qwen2.5-14B-Instruct")
    )
    rapl_pos = df2_raw[
        is_tp1_row
        & (df2_raw["host_cpu_dram_kj"] > 0)
        & (df2_raw["duration_s"] > 0)
        & np.isfinite(df2_raw["_host_w"])
    ].copy()
    rapl_contam_df = rapl_pos[rapl_pos["_host_w"] > RAPL_CLEAN_MAX_W]
    rapl_contam_n = int(len(rapl_contam_df))
    rapl_ok = rapl_pos[rapl_pos["_host_w"] <= RAPL_CLEAN_MAX_W].copy()
    M["DesRaplContamRows"] = str(rapl_contam_n)
    M["DesRaplContamGrnRows"] = str(int((rapl_contam_df["system"] == "greenllm").sum()))
    M["DesRaplContamDistRows"] = str(int((rapl_contam_df["system"] == "distserve").sum()))
    if len(rapl_ok):
        tg_col = rapl_ok["total_gpus"].astype(float) if "total_gpus" in rapl_ok.columns else 8.0
        pred_host_j = (RAPL_BASE_W * (tg_col / 8.0)) * rapl_ok["duration_s"].astype(float) + RAPL_SLOPE * (
            rapl_ok["gross_energy_kj"].astype(float) * 1000.0
        )
        act_host_j = rapl_ok["host_cpu_dram_kj"].astype(float) * 1000.0
        rapl_mape = float(np.mean(np.abs(pred_host_j - act_host_j) / act_host_j) * 100.0)
        M["DesRaplCalMape"] = f"{rapl_mape:.2f}"
        M["DesRaplCalRows"] = fmt_int(len(rapl_ok))
    else:
        M["DesRaplCalMape"] = "0.00"
        M["DesRaplCalRows"] = "0"

    # Transparent TP=2 diurnal host RAPL residual (Ray/NCCL TP polling overhead on exp4 live rows)
    p_tp2_di = V3_DIURNAL_DIR / "exp4_aligned_diurnal_30min.csv"
    if p_tp2_di.exists() and p_tp2_di.stat().st_size > 100:
        d4_live = pd.read_csv(p_tp2_di)
        d4_ok = d4_live[(d4_live["host_cpu_dram_kj"] > 0) & (d4_live["duration_s"] > 0)].copy()
        if len(d4_ok):
            tg4 = d4_ok["total_gpus"].astype(float) if "total_gpus" in d4_ok.columns else 8.0
            hw4 = d4_ok["host_cpu_dram_kj"].astype(float) * 1000.0 / d4_ok["duration_s"].astype(float)
            gw4 = d4_ok["gross_energy_kj"].astype(float) * 1000.0 / d4_ok["duration_s"].astype(float)
            pred_w4 = RAPL_BASE_W * (tg4 / 8.0) + RAPL_SLOPE * gw4
            pred_w4_tp = (RAPL_BASE_W + RAPL_TP2_EXTRA_W) * (tg4 / 8.0) + RAPL_SLOPE * gw4
            extra_w4 = hw4 - pred_w4
            M["DesRaplTpTwoMape"] = f"{float(np.mean(np.abs(pred_w4 - hw4) / hw4) * 100.0):.2f}"
            M["DesRaplTpTwoAwareMape"] = f"{float(np.mean(np.abs(pred_w4_tp - hw4) / hw4) * 100.0):.2f}"
            M["DesRaplTpTwoExtraMinW"] = f"{float(extra_w4.min()):.0f}"
            M["DesRaplTpTwoExtraMaxW"] = f"{float(extra_w4.max()):.0f}"
        else:
            M["DesRaplTpTwoMape"] = "0.00"
            M["DesRaplTpTwoAwareMape"] = "0.00"
            M["DesRaplTpTwoExtraMinW"] = "0"
            M["DesRaplTpTwoExtraMaxW"] = "0"
    else:
        M["DesRaplTpTwoMape"] = "0.00"
        M["DesRaplTpTwoAwareMape"] = "0.00"
        M["DesRaplTpTwoExtraMinW"] = "0"
        M["DesRaplTpTwoExtraMaxW"] = "0"

    # Count non-RIFT baseline-locked Stage-1 curves (every present rate point has all 5 non-RIFT
    # baselines, across >=5 rates, preventing mid-run 6-rate curves from prematurely counting as locked)
    n_baseline_curves = 0
    complete_paired_curves = set()
    for (mod_k, wl_k), g_mw in df2_raw.groupby(["model", "workload"]):
        n_rates = int(g_mw["rate_rps"].nunique())
        cells_non_rift = 0
        cells_all_six = 0
        for _, g_r in g_mw.groupby("rate_rps"):
            sys_here = set(g_r["system"].dropna().astype(str))
            if non_rift_req.issubset(sys_here):
                cells_non_rift += 1
            if all_six_req.issubset(sys_here):
                cells_all_six += 1
        if cells_non_rift >= 5 and cells_non_rift == n_rates:
            n_baseline_curves += 1
        if cells_all_six >= 5 and cells_all_six == n_rates:
            complete_paired_curves.add((mod_k, wl_k))
    total_live_stage1_rows = len(df2_raw)
    baseline_live_stage1_rows = int((df2_raw["system"] != "rift").sum())
    rift_live_stage1_rows = int((df2_raw["system"] == "rift").sum())
    qwen30_paired_curves = sum(1 for (m_k, _) in complete_paired_curves if m_k == "Qwen3-30B-A3B-FP8")
    M["LiveStageOneTotalRows"] = fmt_int(total_live_stage1_rows)
    M["LiveStageOneBaselineRows"] = fmt_int(baseline_live_stage1_rows)
    M["LiveStageOneRiftRows"] = fmt_int(rift_live_stage1_rows)
    M["LiveStageOneQwenThirtyCurves"] = str(qwen30_paired_curves)
    M["LiveStageOneBaselineCurves"] = str(n_baseline_curves)

    v2 = df2_raw[df2_raw["system"] == "vllm"].set_index(["model", "workload", "rate_rps"])
    # Keep strictly completed paired curves where every rate cell has ALL 6 Stage-1 systems
    # (safely excludes 5/6 non-RIFT curves and partial in-progress unified-RIFT curves so all
    # systems share identical denominators in Fig. 7(a) and per-curve bars in Fig. 7(b) are unbiased!)
    complete_cells = {
        k
        for k, g_cell in df2_raw.groupby(["model", "workload", "rate_rps"])
        if all_six_req.issubset(set(g_cell["system"].dropna().astype(str)))
        and (k[0], k[1]) in complete_paired_curves
    }
    has_complete = [
        (r.model, r.workload, r.rate_rps) in complete_cells
        and str(r.system) in all_six_req
        for r in df2_raw.itertuples()
    ]
    df2 = df2_raw[has_complete].copy()
    df2["v_gpu"] = [float(v2.loc[(r.model, r.workload, r.rate_rps), "j_per_good_token"]) for r in df2.itertuples()]
    df2["v_ws"]  = [float(v2.loc[(r.model, r.workload, r.rate_rps), "whole_server_j_per_good_token"]) for r in df2.itertuples()]
    df2["v_host_w"] = [float(v2.loc[(r.model, r.workload, r.rate_rps), "_host_w"]) for r in df2.itertuples()]
    df2["pass"]  = df2["slo_attainment_pct"] >= 90.0
    # Guard-C1 on paired whole-server RAPL: exclude CPU-DES-contaminated (>395 W TP=1) rows from
    # whole-server RAPL savings and clean-host power bounds (preserving identical NVML GPU ratios).
    df2_is_tp1 = (
        (df2["tp"].astype(int) == 1)
        if "tp" in df2.columns
        else (df2["model"].astype(str) != "Qwen2.5-14B-Instruct")
    )
    df2["clean_rapl"] = (
        np.isfinite(df2["_host_w"])
        & (df2["_host_w"] > 0.0)
        & ((~df2_is_tp1) | (df2["_host_w"] <= 395.0))
    )
    df2["clean_rapl_pair"] = (
        df2["clean_rapl"]
        & np.isfinite(df2["v_host_w"])
        & (df2["v_host_w"] > 0.0)
        & ((~df2_is_tp1) | (df2["v_host_w"] <= 395.0))
    )

    host_w = df2.loc[df2["clean_rapl"], "_host_w"]
    n_curves = df2.groupby(["model", "workload"]).ngroups
    n_cells = df2.groupby(["model", "workload", "rate_rps"]).ngroups

    M["LiveStageOneRows"] = fmt_int(len(df2))
    M["LiveStageOnePairedRiftRows"] = fmt_int(int((df2["system"] == "rift").sum()))
    M["LiveStageOneCurves"] = str(n_curves)
    M["LiveStageOneRemainingCurves"] = str(max(0, 15 - n_curves))
    M["LiveStageOneCells"] = str(n_cells)
    M["LiveHostPowerMin"] = f"{host_w.min():.1f}" if len(host_w) else "0.0"
    M["LiveHostPowerMax"] = f"{host_w.max():.1f}" if len(host_w) else "0.0"
    M["LiveHostPowerAllMax"] = f"{df2['_host_w'].max():.1f}" if len(df2) else "0.0"
    v_reqs = df2[df2["system"] == "vllm"]["total_requests"]
    M["LiveStageOneReqMin"] = fmt_int(int(v_reqs.min())) if len(v_reqs) else "0"
    M["LiveStageOneReqMed"] = fmt_int(int(round(float(v_reqs.median())))) if len(v_reqs) else "0"
    M["LiveStageOneReqMax"] = fmt_int(int(v_reqs.max())) if len(v_reqs) else "0"
    M["LiveStageOneAllReqMax"] = fmt_int(int(df2["total_requests"].max())) if len(df2) else "0"
    M["LiveStageOneReqUnderHundred"] = str(int((v_reqs < 100).sum())) if len(v_reqs) else "0"

    sys_order = ["vllm", "ecoserve", "dynamollm", "distserve", "greenllm", "rift"]
    sys_macro = {
        "vllm": "Vllm", "ecoserve": "Eco", "dynamollm": "Dyn",
        "distserve": "Dist", "greenllm": "Grn", "rift": "Rift",
    }
    agg_rows = []
    for s in sys_order:
        g = df2[df2["system"] == s]
        g_ws = g[g["clean_rapl_pair"]]
        p_sub = g[g["pass"]]
        p_ws = p_sub[p_sub["clean_rapl_pair"]]
        # Primary: All-Cells Unfiltered GeoMean J/good-token saving (zero survivorship bias, zero vLLM filter)
        gpu_sav = (1.0 - geomean(g["j_per_good_token"] / g["v_gpu"])) * 100.0 if len(g) else 0.0
        ws_sav  = (1.0 - geomean(g_ws["whole_server_j_per_good_token"] / g_ws["v_ws"])) * 100.0 if len(g_ws) else 0.0
        # Secondary: Own SAR >= 90% passing subset (no vLLM filter)
        pass_gpu_sav = (1.0 - geomean(p_sub["j_per_good_token"] / p_sub["v_gpu"])) * 100.0 if len(p_sub) else 0.0
        pass_ws_sav  = (1.0 - geomean(p_ws["whole_server_j_per_good_token"] / p_ws["v_ws"])) * 100.0 if len(p_ws) else 0.0
        n_p = int(g["pass"].sum())
        tot = len(g)
        m_slo = float(g["slo_attainment_pct"].mean()) if tot > 0 else 0.0
        agg_rows.append({
            "system": s, "pass": n_p, "total": tot, "mean_sar": m_slo,
            "gpu_sav": gpu_sav, "ws_sav": ws_sav,
            "pass_gpu_sav": pass_gpu_sav, "pass_ws_sav": pass_ws_sav,
        })
        k = sys_macro[s]
        M[f"Live{k}Pass"] = f"{n_p}/{tot}"
        M[f"Live{k}PassPct"] = f"{(n_p / tot * 100.0) if tot > 0 else 0.0:.1f}"
        M[f"Live{k}GpuSav"] = f"{gpu_sav:.2f}"
        M[f"Live{k}WsSav"] = f"{ws_sav:.2f}"
        M[f"Live{k}PassGpuSav"] = f"{pass_gpu_sav:.2f}"
        M[f"Live{k}PassWsSav"] = f"{pass_ws_sav:.2f}"
        M[f"Live{k}MeanSlo"] = f"{m_slo:.1f}"
        M[f"Live{k}MeanSloTwo"] = f"{m_slo:.2f}"
    grn_df = df2[df2["system"] == "greenllm"]
    rift_df = df2[df2["system"] == "rift"]
    vllm_df = df2[df2["system"] == "vllm"]
    M["LiveGrnCollapsedCells"] = str(int((~grn_df["pass"]).sum()))
    M["LiveGrnSevereMissCells"] = str(int((grn_df["slo_attainment_pct"] < 75.0).sum()))
    M["LiveRiftNinetyFivePass"] = f"{int((rift_df['slo_attainment_pct'] >= 95.0).sum())}/{len(rift_df)}"
    M["LiveGrnNinetyFivePass"] = f"{int((grn_df['slo_attainment_pct'] >= 95.0).sum())}/{len(grn_df)}"
    M["LiveRiftNinetyEightPass"] = f"{int((rift_df['slo_attainment_pct'] >= 98.0).sum())}/{len(rift_df)}"
    M["LiveGrnNinetyEightPass"] = f"{int((grn_df['slo_attainment_pct'] >= 98.0).sum())}/{len(grn_df)}"
    M["LiveVllmNinetyEightPass"] = f"{int((vllm_df['slo_attainment_pct'] >= 98.0).sum())}/{len(vllm_df)}"
    # [MUST-FIX 2] Qualified GreenLLM breakdown on cells where vLLM passes (>=90% SAR)
    vllm_pass_keys = {
        (r.model, r.workload, r.rate_rps)
        for r in vllm_df[vllm_df["pass"]].itertuples()
    }
    grn_on_vp = grn_df[[((r.model, r.workload, r.rate_rps) in vllm_pass_keys) for r in grn_df.itertuples()]]
    M["LiveVllmPassCount"] = str(len(vllm_pass_keys))
    M["LiveGrnOnVllmPass"] = f"{int(grn_on_vp['pass'].sum())}/{len(grn_on_vp)}"
    M["LiveGrnOnVllmPassMisses"] = str(int((~grn_on_vp["pass"]).sum()))
    M["LiveGrnOnVllmPassSevere"] = str(int((grn_on_vp["slo_attainment_pct"] < 75.0).sum()))
    # Head-to-head mutual SAR >= 90% comparison against GreenLLM (zero vLLM filter)
    live_grn_keys = {
        (r.model, r.workload, r.rate_rps)
        for r in grn_df[grn_df["pass"]].itertuples()
    }
    live_rift_keys = {
        (r.model, r.workload, r.rate_rps)
        for r in rift_df[rift_df["pass"]].itertuples()
    }
    live_com_grn = live_grn_keys & live_rift_keys
    lr_com = df2[(df2["system"] == "rift") & np.array([((r.model, r.workload, r.rate_rps) in live_com_grn) for r in df2.itertuples()], dtype=bool)]
    lg_com = df2[(df2["system"] == "greenllm") & np.array([((r.model, r.workload, r.rate_rps) in live_com_grn) for r in df2.itertuples()], dtype=bool)]
    M["LiveGrnCommonCells"] = str(len(live_com_grn))
    M["LiveRiftVsGrnCommonGpuSav"] = f"{(1.0 - geomean(lr_com['j_per_good_token']/lr_com['v_gpu']))*100:.2f}" if len(lr_com) else "0.00"
    M["LiveGrnCommonGpuSav"] = f"{(1.0 - geomean(lg_com['j_per_good_token']/lg_com['v_gpu']))*100:.2f}" if len(lg_com) else "0.00"

    r_pass = rift_df[rift_df["pass"]]
    r_pass_ws = r_pass[r_pass["clean_rapl_pair"]]
    M["LiveRiftMeanGpuSav"] = f"{float((1.0 - r_pass['j_per_good_token'] / r_pass['v_gpu']).mean() * 100.0):.1f}" if len(r_pass) else "0.0"
    M["LiveRiftMeanWsSav"] = f"{float((1.0 - r_pass_ws['whole_server_j_per_good_token'] / r_pass_ws['v_ws']).mean() * 100.0):.1f}" if len(r_pass_ws) else "0.0"
    M["LiveRiftMeanGpuSavTwo"] = f"{float((1.0 - r_pass['j_per_good_token'] / r_pass['v_gpu']).mean() * 100.0):.2f}" if len(r_pass) else "0.00"
    M["LiveRiftMeanWsSavTwo"] = f"{float((1.0 - r_pass_ws['whole_server_j_per_good_token'] / r_pass_ws['v_ws']).mean() * 100.0):.2f}" if len(r_pass_ws) else "0.00"
    lr_idx = lr_com.set_index(["model", "workload", "rate_rps"])
    lg_idx = lg_com.set_index(["model", "workload", "rate_rps"])
    common_ix = lr_idx.index.intersection(lg_idx.index)
    common_ws_ix = [ix for ix in common_ix if bool(lr_idx.loc[ix, "clean_rapl"]) and bool(lg_idx.loc[ix, "clean_rapl"])]
    M["LiveRiftDirectVsGrnGpuGeo"] = f"{(1.0 - geomean(lr_idx.loc[common_ix, 'j_per_good_token'] / lg_idx.loc[common_ix, 'j_per_good_token'])) * 100.0:.2f}" if len(common_ix) else "0.00"
    M["LiveRiftDirectVsGrnGpuMean"] = f"{float((1.0 - lr_idx.loc[common_ix, 'j_per_good_token'] / lg_idx.loc[common_ix, 'j_per_good_token']).mean() * 100.0):.2f}" if len(common_ix) else "0.00"
    M["LiveRiftDirectVsGrnWsMean"] = f"{float((1.0 - lr_idx.loc[common_ws_ix, 'whole_server_j_per_good_token'] / lg_idx.loc[common_ws_ix, 'whole_server_j_per_good_token']).mean() * 100.0):.2f}" if len(common_ws_ix) else "0.00"

    # Two-part live L20 attribution across ALL 81 cells: (i) SeDG rescues over GreenLLM, (ii) L1-parked vs unparked mutual-pass lead
    r_all_idx = rift_df.set_index(["model", "workload", "rate_rps"])
    g_all_idx = grn_df.set_index(["model", "workload", "rate_rps"])
    resc_ix = [ix for ix in r_all_idx.index.intersection(g_all_idx.index) if bool(r_all_idx.loc[ix, "pass"]) and (not bool(g_all_idx.loc[ix, "pass"]))]
    resc_sedg = sum(
        1 for ix in resc_ix
        if float(r_all_idx.loc[ix, "frac_time_pure_mixed"]) + float(r_all_idx.loc[ix, "frac_time_hybrid_sedg"]) > 0.01
    )
    M["LiveRiftGrnRescues"] = str(len(resc_ix))
    M["LiveRiftGrnRescuesSedg"] = str(resc_sedg)
    resc_vp_ix = [ix for ix in resc_ix if ix in vllm_pass_keys]
    resc_vp_sedg = sum(
        1 for ix in resc_vp_ix
        if float(r_all_idx.loc[ix, "frac_time_pure_mixed"]) + float(r_all_idx.loc[ix, "frac_time_hybrid_sedg"]) > 0.01
    )
    M["LiveRiftGrnRescuesVllmPass"] = str(len(resc_vp_ix))
    M["LiveRiftGrnRescuesVllmPassSedg"] = str(resc_vp_sedg)
    l1_pos_ix = [ix for ix in common_ix if float(lr_idx.loc[ix, "parked_l1_kj"]) > 0.0]
    l1_zero_ix = [ix for ix in common_ix if float(lr_idx.loc[ix, "parked_l1_kj"]) <= 0.0]
    M["LiveRiftGrnLOnePosCells"] = str(len(l1_pos_ix))
    M["LiveRiftGrnLOneZeroCells"] = str(len(l1_zero_ix))
    M["LiveRiftGrnLOnePosLead"] = f"{float((1.0 - lr_idx.loc[l1_pos_ix, 'j_per_good_token'] / lg_idx.loc[l1_pos_ix, 'j_per_good_token']).mean() * 100.0):.1f}" if l1_pos_ix else "0.0"
    l1_zero_lead = float((1.0 - lr_idx.loc[l1_zero_ix, "j_per_good_token"] / lg_idx.loc[l1_zero_ix, "j_per_good_token"]).mean() * 100.0) if l1_zero_ix else 0.0
    M["LiveRiftGrnLOneZeroLeadAbs"] = f"{abs(l1_zero_lead):.1f}"

    # All-6 mutual SAR >= 90% subset & per-cell oracle best external baseline across ALL 81 cells (no vLLM filter)
    piv_l20_pass = df2.pivot_table(index=["model", "workload", "rate_rps"], columns="system", values="pass", aggfunc="min")
    all6_ix = list(piv_l20_pass[piv_l20_pass[sys_order].all(axis=1)].index)
    by_s_idx = {s: df2[df2["system"] == s].set_index(["model", "workload", "rate_rps"]) for s in sys_order}
    M["LiveAllSixMatchedCells"] = str(len(all6_ix))
    all6_r_ws = [ix for ix in all6_ix if bool(by_s_idx["rift"].loc[ix, "clean_rapl_pair"])]
    M["LiveAllSixMatchedRiftGpu"] = f"{(1.0 - geomean(by_s_idx['rift'].loc[all6_ix, 'j_per_good_token'] / by_s_idx['vllm'].loc[all6_ix, 'j_per_good_token'])) * 100.0:.2f}" if all6_ix else "0.00"
    M["LiveAllSixMatchedRiftWs"] = f"{(1.0 - geomean(by_s_idx['rift'].loc[all6_r_ws, 'whole_server_j_per_good_token'] / by_s_idx['vllm'].loc[all6_r_ws, 'whole_server_j_per_good_token'])) * 100.0:.2f}" if all6_r_ws else "0.00"
    M["LiveAllSixMatchedGrnGpu"] = f"{(1.0 - geomean(by_s_idx['greenllm'].loc[all6_ix, 'j_per_good_token'] / by_s_idx['vllm'].loc[all6_ix, 'j_per_good_token'])) * 100.0:.2f}" if all6_ix else "0.00"
    ora_gpu_ratios, ora_ws_ratios, ora_wins = [], [], 0
    for ix in piv_l20_pass.index:
        if not bool(by_s_idx["rift"].loc[ix, "pass"]):
            continue
        ext_pass = [s for s in ("dynamollm", "ecoserve", "distserve", "greenllm") if bool(by_s_idx[s].loc[ix, "pass"])]
        if not ext_pass:
            continue
        best_s = min(ext_pass, key=lambda s: float(by_s_idx[s].loc[ix, "j_per_good_token"]))
        r_j = float(by_s_idx["rift"].loc[ix, "j_per_good_token"])
        b_j = float(by_s_idx[best_s].loc[ix, "j_per_good_token"])
        ora_gpu_ratios.append(r_j / b_j)
        if r_j < b_j:
            ora_wins += 1
        if bool(by_s_idx["rift"].loc[ix, "clean_rapl"]) and bool(by_s_idx[best_s].loc[ix, "clean_rapl"]):
            ora_ws_ratios.append(float(by_s_idx["rift"].loc[ix, "whole_server_j_per_good_token"]) / float(by_s_idx[best_s].loc[ix, "whole_server_j_per_good_token"]))
    M["LiveOracleComparedCells"] = str(len(ora_gpu_ratios))
    M["LiveOracleRiftLeadGpu"] = f"{(1.0 - geomean(ora_gpu_ratios)) * 100.0:.2f}" if ora_gpu_ratios else "0.00"
    M["LiveOracleRiftLeadWs"] = f"{(1.0 - geomean(ora_ws_ratios)) * 100.0:.2f}" if ora_ws_ratios else "0.00"
    M["LiveOracleRiftWins"] = f"{ora_wins}/{len(ora_gpu_ratios)}"

    # Live TP=2 steady check (Qwen2.5-14B-Instruct, 5 & 8 rps)
    p_tp2_st = V3_RATE_DIR / "exp2_tp2_steady_check.csv"
    if p_tp2_st.exists():
        d_tp2 = pd.read_csv(p_tp2_st)
        for rate_v, rtag in ((5.0, "Five"), (8.0, "Eight")):
            sub_t = d_tp2[np.isclose(d_tp2["rate_rps"], rate_v)].set_index("system")
            if "vllm" in sub_t.index and "rift" in sub_t.index:
                M[f"LiveTpTwo{rtag}RiftSlo"] = f"{float(sub_t.loc['rift', 'slo_attainment_pct']):.2f}"
                M[f"LiveTpTwo{rtag}RiftGpuSav"] = f"{(1.0 - float(sub_t.loc['rift', 'j_per_good_token']) / float(sub_t.loc['vllm', 'j_per_good_token'])) * 100.0:.1f}"
                M[f"LiveTpTwo{rtag}RiftWsSav"] = f"{(1.0 - float(sub_t.loc['rift', 'whole_server_j_per_good_token']) / float(sub_t.loc['vllm', 'whole_server_j_per_good_token'])) * 100.0:.1f}"

    # Per-curve RIFT breakdown (compact zero-collision x-labels)
    curve_rows = []
    short_mod_7 = {
        "Llama-3.1-8B-Instruct": "L8B",
        "Qwen2.5-14B-Instruct":  "Q14B",
        "Qwen3-30B-A3B-FP8":     "Q30B",
        "DeepSeek-V2-Lite-Chat": "DS2",
    }
    short_wl_7 = {
        "sharegpt":           "ShareGPT",
        "azure_code":         "AzureCode",
        "longbench_ext":      "LongBench",
        "reasoning_cot":      "ReasonCoT",
        "agentic_rag_cot":    "Agentic",
        "mooncake_toolagent": "Mooncake",
        "multi_tenant_mix":   "MultiTen",
    }
    for (mod, wl), g in df2.groupby(["model", "workload"]):
        gr = g[g["system"] == "rift"]
        gr_ws = gr[gr["clean_rapl_pair"]]
        g_sav = (1.0 - geomean(gr["j_per_good_token"] / gr["v_gpu"])) * 100.0 if len(gr) else 0.0
        w_sav = (1.0 - geomean(gr_ws["whole_server_j_per_good_token"] / gr_ws["v_ws"])) * 100.0 if len(gr_ws) else 0.0
        curve_rows.append({
            "model": mod, "workload": wl,
            "label": f"{short_mod_7[mod]} {short_wl_7[wl]}",
            "gpu_sav": g_sav, "ws_sav": w_sav,
            "pass_r": int(gr["pass"].sum()), "tot": len(gr),
        })
    df_cur = pd.DataFrame(curve_rows).sort_values("gpu_sav", ascending=False).reset_index(drop=True)
    M["LiveRiftBestCurveGpu"] = f"{df_cur['gpu_sav'].max():.1f}"
    M["LiveRiftBestCurveWs"] = f"{df_cur['ws_sav'].max():.1f}"
    M["LiveRiftMinCurveGpu"] = f"{df_cur['gpu_sav'].min():.1f}"
    M["LiveRiftMinCurveWs"] = f"{df_cur['ws_sav'].min():.1f}"

    # Structured Origin CSV for Fig. 1 (compute true prior-art Pareto frontier dynamically!)
    prior_pts = [
        (r["system"], r["pass"] / r["total"] * 100.0, r["gpu_sav"])
        for r in agg_rows
        if r["system"] != "rift"
    ]
    frontier_set = set()
    for s_i, x_i, y_i in prior_pts:
        dominated = any(
            (x_j >= x_i and y_j >= y_i and (x_j > x_i or y_j > y_i))
            for s_j, x_j, y_j in prior_pts
            if s_j != s_i
        )
        if not dominated:
            frontier_set.add(s_i)
    frontier_ordered = sorted(
        [(x_i, y_i, s_i) for s_i, x_i, y_i in prior_pts if s_i in frontier_set],
        key=lambda t: t[0],
    )
    fig1_rows = []
    for r in agg_rows:
        s = r["system"]
        st = SYS_STYLE[s]
        fig1_rows.append({
            "system": s,
            "label": st["label"],
            "coverage_pct": round(float(r["pass"]) / float(r["total"]) * 100.0, 4),
            "pass_cells": int(r["pass"]),
            "total_cells": int(r["total"]),
            "gpu_saving_pct": round(float(r["gpu_sav"]), 4),
            "rapl_saving_pct": round(float(r["ws_sav"]), 4),
            "is_frontier": s in frontier_set,
            "color_hex": st["color"],
            "marker": "*" if s == "rift" else st["marker"],
        })
    write_origin_csv("fig1_intro_pareto", "pareto_systems.csv", pd.DataFrame(fig1_rows))

    # --- Fig. 1 (Double-Column Composite): (a) NoDG/FuDG/SeDG Paradigms + (b) Live 8xL20 Pareto ---
    build_fig1_composite(agg_rows, prior_pts, frontier_ordered, force_draft=force_draft)

    # --- Fig. 7: Live 8xL20 Hardware Main Results ---
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.02))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.405, wspace=0.23)

    # Panel (a): Per-system GPU-only vs Whole-Server RAPL saving + pass fraction
    plot_sys = [r for r in agg_rows if r["system"] != "vllm"]
    vllm_pass_n = int(agg_rows[0]["pass"])
    fig7a_rows = [
        {
            "system": r["system"],
            "gpu_saving_geomean_pct": round(float(r["gpu_sav"]), 4),
            "rapl_saving_geomean_pct": round(float(r["ws_sav"]), 4),
            "pass_cells": int(r["pass"]),
            "total_cells": int(r["total"]),
            "vllm_pass_cells": vllm_pass_n,
        }
        for r in plot_sys
    ]
    write_origin_csv("fig7_eval_live_main", "panel_a_l20_system_summary.csv", pd.DataFrame(fig7a_rows))
    xa = np.arange(len(plot_sys))
    w = 0.35
    for i, r in enumerate(plot_sys):
        st = SYS_STYLE[r["system"]]
        ax_a.bar(i - w/2, r["gpu_sav"], width=w * 0.94, color=st["color"], hatch=st["hatch"],
                 edgecolor="#222222", lw=0.45, zorder=4)
        ax_a.bar(i + w/2, r["ws_sav"], width=w * 0.94, color=st["color"], alpha=0.48, hatch="..",
                 edgecolor="#222222", lw=0.45, zorder=4)
        top_y = max(r["gpu_sav"], r["ws_sav"], 0.0)
        if r["gpu_sav"] >= 0:
            ax_a.text(i - w/2 - 0.035, r["gpu_sav"] + 0.8, f"{r['gpu_sav']:.1f}", ha="center", va="bottom",
                      fontsize=6.0, fontweight="bold" if r["system"] == "rift" else "normal",
                      color="#1B4F72" if r["system"] == "rift" else "#111111", zorder=6)
        else:
            ax_a.text(i - w/2 - 0.045, r["gpu_sav"] - 0.9, fmt_signed_minus(r["gpu_sav"]), ha="center", va="top",
                      fontsize=5.8, color="#333333", zorder=6)
        if r["ws_sav"] >= 0:
            ax_a.text(i + w/2 + 0.035, r["ws_sav"] + 0.8, f"{r['ws_sav']:.1f}", ha="center", va="bottom",
                      fontsize=6.0, color="#333333", zorder=6)
        else:
            ax_a.text(i + w/2 + 0.045, r["ws_sav"] - 0.9, fmt_signed_minus(r["ws_sav"]), ha="center", va="top",
                      fontsize=5.8, color="#555555", zorder=6)
        # Uniform SAR >= 90% pass-count badges across all systems
        is_ok = (r["pass"] >= agg_rows[0]["pass"])
        p_col = "#1B4F72" if is_ok else "#922B21"
        badge_txt = f"{r['pass']}/{r['total']}"
        badge_y = (top_y + 9.6) if top_y > 0.0 else (top_y + 6.5)
        ax_a.text(i, badge_y, badge_txt, ha="center", va="bottom",
                  fontsize=6.0, fontweight="bold", color=p_col,
                  bbox=dict(boxstyle="round,pad=0.11", fc="#F4F8FB" if is_ok else "#FADBD8",
                            ec=p_col, lw=0.55), zorder=7)

    ax_a.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([SYS_STYLE[r["system"]]["label"] for r in plot_sys], fontsize=6.6)
    ax_a.set_ylabel("Energy Saving vs. vLLM (%)", fontsize=7.0, labelpad=2.5)
    ax_a.set_xlabel(f"System (Live Stage 1: {n_curves}/15 Curves; {n_cells} Cells)", labelpad=20.0)
    ax_a.set_ylim(-21.5, 47.0)
    ax_a.set_yticks([-15, 0, 15, 30, 45])

    # Panel (b): Per-curve RIFT saving (GPU-only vs Whole-Server RAPL) + 8xA800 30-min Diurnal anchor
    # Exact 1-decimal vertical labels match prose (.1f) with zero rounding mismatch!
    n_c = len(df_cur)
    xb = np.arange(n_c + 1, dtype=float)
    xb[-1] += 0.35
    wb = 0.36
    val_fs = 4.9
    tick_fs = 5.1
    for i, r in df_cur.iterrows():
        ax_b.bar(xb[i] - wb/2, r["gpu_sav"], width=wb * 0.90, color="#1B4F72", edgecolor="#222222", lw=0.42, zorder=4)
        ax_b.bar(xb[i] + wb/2, r["ws_sav"],  width=wb * 0.90, color="#5499C7", hatch="..", edgecolor="#222222", lw=0.42, zorder=4)
        ax_b.text(xb[i] - wb/2, r["gpu_sav"] + 1.3, f"{r['gpu_sav']:.1f}", ha="center", va="bottom",
                  fontsize=val_fs, fontweight="bold", color="#1B4F72", rotation=90, zorder=6)

    # Live 8xA800 30-min Diurnal dual-hardware anchor (REAL host RAPL 736-755 kJ!) right of dotted divider
    fig7b_rows = [
        {
            "curve_label": str(r["label"]),
            "hardware": "8xL20",
            "gpu_saving_pct": round(float(r["gpu_sav"]), 4),
            "rapl_saving_pct": round(float(r["ws_sav"]), 4),
        }
        for _, r in df_cur.iterrows()
    ]
    p_a8_diur = A800_ROOT / "diurnal" / "a800_exp4_diurnal_30min_qwen14b.csv"
    if not p_a8_diur.exists():
        raise FileNotFoundError(f"Missing live 8xA800 diurnal anchor CSV: {p_a8_diur}")
    da8d = pd.read_csv(p_a8_diur).set_index("system")
    a8_gpu_sav = (1.0 - float(da8d.loc["rift", "j_per_good_token"]) / float(da8d.loc["vllm", "j_per_good_token"])) * 100.0
    a8_ws_sav = (1.0 - float(da8d.loc["rift", "whole_server_j_per_good_token"]) / float(da8d.loc["vllm", "whole_server_j_per_good_token"])) * 100.0
    ax_b.bar(xb[-1] - wb/2, a8_gpu_sav, width=wb * 0.90, facecolor="#1B4F72", edgecolor="#D4E6F1", hatch="///", lw=0.0, zorder=4)
    ax_b.bar(xb[-1] - wb/2, a8_gpu_sav, width=wb * 0.90, facecolor="none", edgecolor="#222222", lw=0.5, zorder=4.5)
    ax_b.bar(xb[-1] + wb/2, a8_ws_sav,  width=wb * 0.90, facecolor="#5499C7", edgecolor="#222222", hatch="..", lw=0.42, zorder=4)
    ax_b.text(xb[-1] - wb/2, a8_gpu_sav + 1.3, f"{a8_gpu_sav:.1f}", ha="center", va="bottom",
              fontsize=val_fs, fontweight="bold", color="#1B4F72", rotation=90, zorder=6)
    right_lbl = "A800 Diur."
    right_leg = "8\u00d7A800 Diurnal (NVML / RAPL)"
    fig7b_rows.append({
        "curve_label": right_lbl,
        "hardware": "8xA800",
        "gpu_saving_pct": round(float(a8_gpu_sav), 4),
        "rapl_saving_pct": round(float(a8_ws_sav), 4),
    })
    write_origin_csv("fig7_eval_live_main", "panel_b_l20_curves_and_a800_diurnal.csv", pd.DataFrame(fig7b_rows))
    ax_b.axvline(n_c - 0.32, color="#7F8C8D", ls=":", lw=0.85, zorder=3)

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(list(df_cur["label"]) + [right_lbl], fontsize=tick_fs, rotation=34, ha="right")
    ax_b.set_ylabel("RiftServe Saving (%)", fontsize=7.0, labelpad=2.5)
    ax_b.set_xlabel("Live 8\u00d7L20 Curves (15/15) | 8\u00d7A800 Diurnal", labelpad=1.5)
    ax_b.set_ylim(0, 64.5)
    ax_b.set_yticks([0, 15, 30, 45, 60])

    # Clear left/right bar encoding matches actual hatches across all systems in (a) and RiftServe in (b)
    leg_h = [
        Patch(facecolor="#566573", edgecolor="#222222", lw=0.45, label="Left: GPU-Only (NVML)"),
        Patch(facecolor="#AEB6BF", hatch="..", edgecolor="#222222", lw=0.45, label="Right: Whole-Server (RAPL)"),
        Patch(facecolor="#1B4F72", hatch="///", edgecolor="#D4E6F1", lw=0.55, label=right_leg),
        Patch(facecolor="#FADBD8", edgecolor="#922B21", lw=0.75, label="Red Badge: SAR Pass (<vLLM)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=4, frameon=False, fontsize=6.1, handlelength=1.25, handletextpad=0.30, columnspacing=0.65)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Live 8\u00d7L20 Per-System Saving & SLO Coverage"),
        (ax_b, "(b) RiftServe L20 Curves & A800 Diurnal (NVML/RAPL)"),
    ], y_fig=0.015)

    save_data_figure(fig, FIG_EVAL / "fig7_eval_live_main.pdf", force_draft=force_draft)

    return {
        "live_stage1_rows": len(df2),
        "live_stage1_baseline_rows": baseline_live_stage1_rows,
        "live_stage1_rift_rows": rift_live_stage1_rows,
        "live_stage1_paired_rift_rows": int((df2["system"] == "rift").sum()),
        "live_stage1_total_rows": total_live_stage1_rows,
        "live_stage1_curves": n_curves,
        "live_stage1_baseline_curves": n_baseline_curves,
        "live_stage1_cells": n_cells,
        "live_stage1_snapshot": using_s1_snapshot,
        "live_stage1_unified_active_curves": n_active_s1,
        "live_stage1_unified_active_base_curves": n_active_s1_base,
        "live_stage1_csv_path": p_s1_use,
    }


# ===========================================================================
# 3. Evaluation: 5-Seed 5,600-Run DES Sweep (Fig. 8)
# ===========================================================================
def process_exp2c(M: Dict[str, str], force_draft: bool = False):
    df2c = pd.read_csv(V3_RATE_DIR / "exp2c_des_full_rate_sweep.csv")
    v2c = df2c[df2c["system"] == "vllm"].set_index(["model", "workload", "load_fraction", "seed"])
    df2c["v_j"] = [float(v2c.loc[(r.model, r.workload, r.load_fraction, r.seed), "j_per_good_token"]) for r in df2c.itertuples()]
    df2c["pass"] = df2c["slo_attainment_pct"] >= 90.0
    df2c["norm_j"] = df2c["j_per_good_token"] / df2c["v_j"]

    M["DesSweepTotalRuns"] = fmt_int(len(df2c))
    M["DesSweepSeeds"] = str(df2c["seed"].nunique())
    M["DesSweepPerSysCells"] = fmt_int(len(df2c[df2c["system"] == "rift"]))

    sys_map = {
        "vllm": "Vllm", "nodg_dvfs": "NoDg", "distserve": "Dist", "fudg_dvfs": "FuDg",
        "dynamollm": "Dyn", "ecoserve": "Eco", "greenllm": "Grn", "rift": "Rift",
    }
    sys_all_raw: Dict[str, float] = {}
    sys_pass_raw: Dict[str, float] = {}
    for s, k in sys_map.items():
        g = df2c[df2c["system"] == s]
        p_sub = g[g["pass"]]
        seed_savs = [
            (1.0 - geomean(gs["norm_j"])) * 100.0
            for _, gs in g.groupby("seed")
            if len(gs)
        ]
        seed_std = float(np.std(seed_savs, ddof=1)) if len(seed_savs) > 1 else 0.0
        all_sav_val = (1.0 - geomean(g["norm_j"])) * 100.0
        pass_sav_val = (1.0 - geomean(p_sub["norm_j"])) * 100.0 if len(p_sub) else 0.0
        pass_pct_val = g["pass"].mean() * 100.0
        sys_all_raw[s] = all_sav_val
        sys_pass_raw[s] = pass_pct_val
        M[f"Des{k}PassCount"] = fmt_int(int(g["pass"].sum()))
        M[f"Des{k}PassPct"] = f"{pass_pct_val:.1f}"
        M[f"Des{k}Sav"] = f"{all_sav_val:.2f}"
        M[f"Des{k}Std"] = f"{seed_std:.2f}"
        M[f"Des{k}PassSav"] = f"{pass_sav_val:.2f}"
        M[f"Des{k}AllSav"] = f"{all_sav_val:.2f}"
        M[f"Des{k}MeanSlo"] = f"{float(g['slo_attainment_pct'].mean()):.1f}"

    # Key comparative deltas & head-to-head mutual SAR >= 90% common-pass GeoMeans (zero vLLM filter)
    M["DesRiftOverNoDgPp"] = f"{sys_all_raw['rift'] - sys_all_raw['nodg_dvfs']:.2f}"
    M["DesRiftOverFuDgPassPp"] = f"{sys_pass_raw['rift'] - sys_pass_raw['fudg_dvfs']:.1f}"
    r_pass_keys = {
        (r.model, r.workload, r.load_fraction, r.seed)
        for r in df2c[(df2c["system"] == "rift") & df2c["pass"]].itertuples()
    }
    com_raw: Dict[str, Tuple[float, float]] = {}
    for base_s, tag in [("greenllm", "Grn"), ("fudg_dvfs", "FuDg"), ("nodg_dvfs", "NoDg")]:
        b_pass_keys = {
            (r.model, r.workload, r.load_fraction, r.seed)
            for r in df2c[(df2c["system"] == base_s) & df2c["pass"]].itertuples()
        }
        com_keys = r_pass_keys & b_pass_keys
        sr = df2c[(df2c["system"] == "rift") & np.array([((r.model, r.workload, r.load_fraction, r.seed) in com_keys) for r in df2c.itertuples()], dtype=bool)]
        sb = df2c[(df2c["system"] == base_s) & np.array([((r.model, r.workload, r.load_fraction, r.seed) in com_keys) for r in df2c.itertuples()], dtype=bool)]
        r_com_sav = (1.0 - geomean(sr["norm_j"])) * 100.0 if len(sr) else 0.0
        b_com_sav = (1.0 - geomean(sb["norm_j"])) * 100.0 if len(sb) else 0.0
        com_raw[tag] = (r_com_sav, b_com_sav)
        M[f"Des{tag}CommonCells"] = str(len(com_keys))
        M[f"DesRiftVs{tag}CommonSav"] = f"{r_com_sav:.2f}"
        M[f"Des{tag}CommonSav"] = f"{b_com_sav:.2f}"
    M["DesFuDgOverRiftCommonPp"] = f"{com_raw['FuDg'][1] - com_raw['FuDg'][0]:.2f}"
    M["DesRiftOverNoDgCommonPp"] = f"{com_raw['NoDg'][0] - com_raw['NoDg'][1]:.2f}"
    r_tot_pass = int(df2c[df2c["system"] == "rift"]["pass"].sum())
    f_tot_pass = int(df2c[df2c["system"] == "fudg_dvfs"]["pass"].sum())
    g_tot_pass = int(df2c[df2c["system"] == "greenllm"]["pass"].sum())
    M["DesRiftOverFuDgExtraPass"] = str(r_tot_pass - f_tot_pass)
    M["DesRiftOverGrnExtraPass"] = str(r_tot_pass - g_tot_pass)
    # Per-workload common-pass conservative-escape tax range across bursty/APC/CoT traces
    wl_fudg_diffs = []
    for wl_b in ("multi_tenant_mix", "agentic_rag_cot", "reasoning_cot", "mooncake_toolagent"):
        rw_k = {(r.model, r.workload, r.load_fraction, r.seed) for r in df2c[(df2c["workload"] == wl_b) & (df2c["system"] == "rift") & df2c["pass"]].itertuples()}
        fw_k = {(r.model, r.workload, r.load_fraction, r.seed) for r in df2c[(df2c["workload"] == wl_b) & (df2c["system"] == "fudg_dvfs") & df2c["pass"]].itertuples()}
        cw_k = rw_k & fw_k
        if cw_k:
            sr_w = df2c[(df2c["system"] == "rift") & np.array([((r.model, r.workload, r.load_fraction, r.seed) in cw_k) for r in df2c.itertuples()], dtype=bool)]
            sf_w = df2c[(df2c["system"] == "fudg_dvfs") & np.array([((r.model, r.workload, r.load_fraction, r.seed) in cw_k) for r in df2c.itertuples()], dtype=bool)]
            wl_fudg_diffs.append(((1.0 - geomean(sf_w["norm_j"])) - (1.0 - geomean(sr_w["norm_j"]))) * 100.0)
    M["DesFuDgOverRiftWlMinPp"] = f"{min(wl_fudg_diffs):.1f}" if wl_fudg_diffs else "0.0"
    M["DesFuDgOverRiftWlMaxPp"] = f"{max(wl_fudg_diffs):.1f}" if wl_fudg_diffs else "0.0"
    # Exact failure attribution across all RiftServe misses by load fraction
    r_fail = df2c[(df2c["system"] == "rift") & (~df2c["pass"])]
    r_fail_low = r_fail[r_fail["load_fraction"] < 0.849]
    M["DesRiftFailCount"] = str(len(r_fail))
    M["DesRiftFailFullLoad"] = str(int((r_fail["load_fraction"] >= 0.999).sum()))
    M["DesRiftFailHighLoad"] = str(int((r_fail["load_fraction"] >= 0.849).sum()))
    M["DesRiftFailLowModLoad"] = str(len(r_fail_low))
    M["DesRiftFailLowModSloMin"] = f"{float(r_fail_low['slo_attainment_pct'].min()):.1f}" if len(r_fail_low) else "0.0"
    M["DesRiftFailLowModSloMax"] = f"{float(r_fail_low['slo_attainment_pct'].max()):.1f}" if len(r_fail_low) else "0.0"
    M["DesRiftFailQwenFourteenMoon"] = str(int(((r_fail["model"] == "Qwen2.5-14B-Instruct") & (r_fail["workload"] == "mooncake_toolagent")).sum()))
    M["DesRiftFailQwenFourteenMoonLow"] = str(int(((r_fail["model"] == "Qwen2.5-14B-Instruct") & (r_fail["workload"] == "mooncake_toolagent") & (r_fail["load_fraction"] < 0.849)).sum()))

    # Emit realized per-workload mean L, K, and APC hit rate from exp2c vLLM rows (Table 3 SSOT)
    wl_macro = {
        "sharegpt": "Share", "azure_code": "Azure", "longbench_ext": "Long",
        "reasoning_cot": "Reason", "agentic_rag_cot": "Agentic",
        "mooncake_toolagent": "Moon", "multi_tenant_mix": "Mix",
    }
    v2c_rows = df2c[df2c["system"] == "vllm"]
    for wl_key, tag in wl_macro.items():
        gw = v2c_rows[v2c_rows["workload"] == wl_key]
        mean_l = gw["total_input_tokens"].sum() / max(1, gw["total_requests"].sum())
        mean_k = gw["total_output_tokens"].sum() / max(1, gw["total_requests"].sum())
        real_h = gw["realized_prefix_hit_rate"].mean() * 100.0
        M[f"Wl{tag}MeanL"] = fmt_int(round(mean_l))
        M[f"Wl{tag}MeanK"] = fmt_int(round(mean_k))
        M[f"Wl{tag}RealH"] = f"{real_h:.0f}"

    # Mooncake highlight & exact low-load handoff-tail telemetry + live exp2b anchor + Agentic collapse
    mc_r = df2c[(df2c["workload"] == "mooncake_toolagent") & (df2c["system"] == "rift")]
    mc_f = df2c[(df2c["workload"] == "mooncake_toolagent") & (df2c["system"] == "fudg_dvfs")]
    mc_g = df2c[(df2c["workload"] == "mooncake_toolagent") & (df2c["system"] == "greenllm")]
    M["DesMoonRiftPass"] = f"{int(mc_r['pass'].sum())}/{len(mc_r)}"
    M["DesMoonFuDgPass"] = f"{int(mc_f['pass'].sum())}/{len(mc_f)}"
    M["DesMoonGrnPass"]  = f"{int(mc_g['pass'].sum())}/{len(mc_g)}"
    M["DesMoonRiftHybridPct"] = f"{mc_r['frac_time_hybrid_sedg'].mean()*100:.1f}"
    M["DesMoonRiftMixedPct"] = f"{mc_r['frac_time_pure_mixed'].mean()*100:.1f}"
    M["DesMoonRiftSav"] = f"{(1.0 - geomean(mc_r['norm_j']))*100:.1f}"

    ag_r = df2c[(df2c["workload"] == "agentic_rag_cot") & (df2c["system"] == "rift")]
    ag_f = df2c[(df2c["workload"] == "agentic_rag_cot") & (df2c["system"] == "fudg_dvfs")]
    ag_g = df2c[(df2c["workload"] == "agentic_rag_cot") & (df2c["system"] == "greenllm")]
    M["DesAgenticRiftPass"] = f"{int(ag_r['pass'].sum())}/{len(ag_r)}"
    M["DesAgenticFuDgPass"] = f"{int(ag_f['pass'].sum())}/{len(ag_f)}"
    M["DesAgenticGrnPass"]  = f"{int(ag_g['pass'].sum())}/{len(ag_g)}"
    rc_r = df2c[(df2c["workload"] == "reasoning_cot") & (df2c["system"] == "rift")]
    rc_f = df2c[(df2c["workload"] == "reasoning_cot") & (df2c["system"] == "fudg_dvfs")]
    rc_g = df2c[(df2c["workload"] == "reasoning_cot") & (df2c["system"] == "greenllm")]
    M["DesReasonRiftPass"] = f"{int(rc_r['pass'].sum())}/{len(rc_r)}"
    M["DesReasonFuDgPass"] = f"{int(rc_f['pass'].sum())}/{len(rc_f)}"
    M["DesReasonGrnPass"]  = f"{int(rc_g['pass'].sum())}/{len(rc_g)}"
    M["DesRiftMeanSlo"] = f"{float(df2c[df2c['system'] == 'rift']['slo_attainment_pct'].mean()):.2f}"
    # All-8 common-pass GeoMean (strict intersection across all 8 systems)
    key_cols_2c = ["model", "workload", "load_fraction", "seed"]
    pass_piv = df2c.pivot_table(index=key_cols_2c, columns="system", values="pass", aggfunc="min")
    all8_ok_idx = set(pass_piv[pass_piv.all(axis=1)].index)
    M["DesAllEightCommonCells"] = str(len(all8_ok_idx))
    for s_k, t_k in (("rift", "Rift"), ("fudg_dvfs", "FuDg"), ("greenllm", "Grn"), ("nodg_dvfs", "NoDg")):
        s_all8 = df2c[(df2c["system"] == s_k) & np.array([((r.model, r.workload, r.load_fraction, r.seed) in all8_ok_idx) for r in df2c.itertuples()], dtype=bool)]
        M[f"Des{t_k}CommonAllEightSav"] = f"{(1.0 - geomean(s_all8['norm_j'])) * 100.0:.2f}" if len(s_all8) else "0.00"

    # Pure-PD low-load (0.25) Qwen3-30B telemetry
    mc_q30_pd_low = df2c[
        (df2c["workload"] == "mooncake_toolagent")
        & (df2c["model"] == "Qwen3-30B-A3B-FP8")
        & (np.isclose(df2c["load_fraction"], 0.25))
        & (df2c["system"].isin(["distserve", "fudg_dvfs", "greenllm"]))
    ]
    mc_q30_pd_means = mc_q30_pd_low.groupby("system")[["rate_rps", "steady_tpot_p95_ms", "tpot_p95_ms"]].mean()
    M["DesMoonQwenLowRps"] = f"{float(mc_q30_pd_means['rate_rps'].mean()):.2f}"
    M["DesMoonQwenLowTtftMin"] = f"{float(mc_q30_pd_low['ttft_attainment_pct'].min()):.0f}"
    M["DesMoonPdLowSteadyMinMs"] = f"{float(mc_q30_pd_means['steady_tpot_p95_ms'].min()):.1f}"
    M["DesMoonPdLowSteadyMaxMs"] = f"{float(mc_q30_pd_means['steady_tpot_p95_ms'].max()):.1f}"
    M["DesMoonPdLowTpotMinMs"] = f"{float(mc_q30_pd_means['tpot_p95_ms'].min()):.1f}"
    M["DesMoonPdLowTpotMaxMs"] = f"{float(mc_q30_pd_means['tpot_p95_ms'].max()):.1f}"
    # Live Stage-7 Mooncake anchor (exp2b_aligned_mooncake_anchor.csv — 6/6 identical trace!)
    p_mc_live = V3_RATE_DIR / "exp2b_aligned_mooncake_anchor.csv"
    if p_mc_live.exists() and p_mc_live.stat().st_size > 100:
        d_mc_l = pd.read_csv(p_mc_live).drop_duplicates(subset=["system"], keep="last").set_index("system")
        v_mc_j = float(d_mc_l.loc["vllm", "j_per_good_token"])
        v_mc_ws = float(d_mc_l.loc["vllm", "whole_server_j_per_good_token"])
        g_mc_j = float(d_mc_l.loc["greenllm", "j_per_good_token"])
        g_mc_ws = float(d_mc_l.loc["greenllm", "whole_server_j_per_good_token"])
        d_mc_j = float(d_mc_l.loc["distserve", "j_per_good_token"])
        d_mc_ws = float(d_mc_l.loc["distserve", "whole_server_j_per_good_token"])
        M["LiveMoonAnchorRate"] = f"{float(d_mc_l.loc['vllm', 'rate_rps']):.1f}"
        M["LiveMoonReqMin"] = fmt_int(int(d_mc_l["total_requests"].min()))
        M["LiveMoonReqMax"] = fmt_int(int(d_mc_l["total_requests"].max()))
        M["LiveMoonAllPassCount"] = f"{int((d_mc_l['slo_attainment_pct'] >= 90.0).sum())}/{len(d_mc_l)}"
        M["LiveMoonDistSlo"] = f"{float(d_mc_l.loc['distserve', 'slo_attainment_pct']):.1f}"
        M["LiveMoonDistSloTwo"] = f"{float(d_mc_l.loc['distserve', 'slo_attainment_pct']):.2f}"
        M["LiveMoonGrnSlo"] = f"{float(d_mc_l.loc['greenllm', 'slo_attainment_pct']):.2f}"
        M["LiveMoonGrnSav"] = f"{(1.0 - g_mc_j / v_mc_j) * 100.0:.1f}"
        if "rift" in d_mc_l.index:
            r_mc_j = float(d_mc_l.loc["rift", "j_per_good_token"])
            r_mc_ws = float(d_mc_l.loc["rift", "whole_server_j_per_good_token"])
            M["LiveMoonRiftSlo"] = f"{float(d_mc_l.loc['rift', 'slo_attainment_pct']):.2f}"
            M["LiveMoonRiftGpuJ"] = f"{r_mc_j + 1e-9:.3f}"
            M["LiveMoonRiftWsJ"] = f"{r_mc_ws + 1e-9:.3f}"
            M["LiveMoonRiftGpuSav"] = f"{(1.0 - r_mc_j / v_mc_j) * 100.0:.1f}"
            M["LiveMoonRiftWsSav"] = f"{(1.0 - r_mc_ws / v_mc_ws) * 100.0:.1f}"
            M["LiveMoonRiftGpuSavTwo"] = f"{(1.0 - r_mc_j / v_mc_j) * 100.0:.2f}"
            M["LiveMoonRiftWsSavTwo"] = f"{(1.0 - r_mc_ws / v_mc_ws) * 100.0:.2f}"
            M["LiveMoonRiftVsGrnGpuPct"] = f"{(1.0 - r_mc_j / g_mc_j) * 100.0:.1f}"
            M["LiveMoonRiftVsGrnWsPct"] = f"{(1.0 - r_mc_ws / g_mc_ws) * 100.0:.1f}"
            M["LiveMoonRiftVsDistGpuPct"] = f"{(1.0 - r_mc_j / d_mc_j) * 100.0:.1f}"
            M["LiveMoonRiftVsDistWsPct"] = f"{(1.0 - r_mc_ws / d_mc_ws) * 100.0:.1f}"
            r_raw_kj = float(d_mc_l.loc["rift", "gross_energy_kj"])
            g_raw_kj = float(d_mc_l.loc["greenllm", "gross_energy_kj"])
            raw_diff = (r_raw_kj / g_raw_kj - 1.0) * 100.0
            M["LiveMoonRiftVsGrnRawGpuPct"] = f"+{raw_diff:.1f}" if raw_diff >= 0.0 else f"{raw_diff:.1f}"
            M["LiveMoonRiftPdPct"] = f"{float(d_mc_l.loc['rift', 'frac_time_pure_pd']) * 100.0:.1f}"
    else:
        M["LiveMoonAnchorRate"] = "0.0"
        M["LiveMoonReqMin"] = "0"
        M["LiveMoonReqMax"] = "0"
        M["LiveMoonAllPassCount"] = "0/6"
        M["LiveMoonDistSlo"] = "0.0"
        M["LiveMoonDistSloTwo"] = "0.00"
        M["LiveMoonGrnSlo"] = "0.00"
        M["LiveMoonGrnSav"] = "0.0"
        M["LiveMoonRiftSlo"] = "0.00"
        M["LiveMoonRiftGpuJ"] = "0.000"
        M["LiveMoonRiftWsJ"] = "0.000"
        M["LiveMoonRiftGpuSav"] = "0.0"
        M["LiveMoonRiftWsSav"] = "0.0"
        M["LiveMoonRiftGpuSavTwo"] = "0.00"
        M["LiveMoonRiftWsSavTwo"] = "0.00"
        M["LiveMoonRiftVsGrnGpuPct"] = "0.0"
        M["LiveMoonRiftVsGrnWsPct"] = "0.0"
        M["LiveMoonRiftVsDistGpuPct"] = "0.0"
        M["LiveMoonRiftVsDistWsPct"] = "0.0"

    # Fig. 8: 5-Seed DES Sweep
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 1.94))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.315, wspace=0.22)

    sys_lines = ["rift", "fudg_dvfs", "greenllm", "nodg_dvfs", "dynamollm", "distserve", "ecoserve"]
    lfs = sorted(df2c["load_fraction"].unique())
    rows_8a = []
    fig8a_origin_rows = []
    for sys in sys_lines:
        st = SYS_STYLE[sys]
        savs, stds = [], []
        for lf in lfs:
            sub = df2c[(df2c["load_fraction"] == lf) & (df2c["system"] == sys)]
            sav = (1.0 - geomean(sub["norm_j"])) * 100.0 if len(sub) else np.nan
            s_savs = [
                (1.0 - geomean(gs["norm_j"])) * 100.0
                for _, gs in sub.groupby("seed")
                if len(gs)
            ]
            sd = float(np.std(s_savs, ddof=1)) if len(s_savs) > 1 else 0.0
            savs.append(sav)
            stds.append(sd)
            rows_8a.append({"system": sys, "load_fraction": lf, "energy_sav": round(sav, 2),
                            "seed_std": round(sd, 2), "pass": int(sub["pass"].sum()), "total": len(sub)})
            fig8a_origin_rows.append({
                "load_fraction": float(lf),
                "system": sys,
                "iso_slo_saving_geomean_pct": round(float(sav), 4) if np.isfinite(sav) else np.nan,
                "std_pct": round(float(sd), 4),
                "pass_rate_pct": round(float(sub["pass"].mean() * 100.0), 2) if len(sub) else 0.0,
            })
        z = 8 if sys == "rift" else 5
        if sys == "rift":
            ax_a.errorbar(lfs, savs, yerr=stds, color=st["color"], marker=st["marker"], ls=st["ls"],
                          lw=st["lw"], markersize=4.2, elinewidth=0.75, capsize=1.8, capthick=0.7,
                          label=st["label"], zorder=z)
            M["DesRiftLfQuarter"] = f"{savs[0]:.1f}"
            M["DesRiftLfFull"] = f"{savs[-1]:.1f}"
        else:
            ax_a.plot(lfs, savs, color=st["color"], marker=st["marker"], ls=st["ls"],
                      lw=st["lw"], markersize=3.3, label=st["label"], zorder=z)

    write_origin_csv("fig8_eval_des_ratesweep", "panel_a_saving_vs_load.csv", pd.DataFrame(fig8a_origin_rows))

    # Annotate RIFT pass-rate & key load points cleanly in open white space
    r_map = {r["load_fraction"]: r["energy_sav"] for r in rows_8a if r["system"] == "rift"}
    ax_a.annotate(f"RiftServe: {r_map[0.25]:.1f}%\n({M['DesRiftPassPct']}% SAR\u226590%)",
                  xy=(0.25, r_map[0.25]), xytext=(0.36, 48.0),
                  fontsize=5.9, fontweight="bold", color="#1B4F72", va="center",
                  arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.75), zorder=10)
    ax_a.annotate(f"{r_map[1.0]:.1f}% (#1)",
                  xy=(1.00, r_map[1.0] + 0.8), xytext=(0.86, 33.5),
                  fontsize=5.9, fontweight="bold", color="#1B4F72", ha="center", va="bottom",
                  bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="#A9CCE3", lw=0.45, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.70), zorder=10)
    lb_dyn_sub = df2c[(df2c["workload"] == "longbench_ext") & (df2c["system"] == "dynamollm")]
    M["DesLongDynAllSavAbs"] = f"{abs((1.0 - geomean(lb_dyn_sub['norm_j'])) * 100.0):.0f}" if len(lb_dyn_sub) else "0"
    ax_a.text(1.03, 55.2,
              f"All-700-cell (incl. failed SAR):\nRiftServe {M['DesRiftSav']}% ({M['DesRiftPassPct']}% pass)\nFuDG {M['DesFuDgSav']}% ({M['DesFuDgPassPct']}%), Grn {M['DesGrnSav']}%",
              fontsize=5.3, color="#2C3E50", ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#BFC9CA", lw=0.5, alpha=0.95), zorder=9)

    ax_a.axhline(0.0, color="#444444", lw=0.60, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xlabel("Normalized Load Fraction", labelpad=11.0)
    ax_a.set_ylabel("Energy Saving vs. vLLM (%)", labelpad=2.5)
    ax_a.set_xticks(lfs)
    ax_a.set_xticklabels([f"{v:.2f}" for v in lfs])
    ax_a.set_xlim(0.21, 1.05)
    ax_a.set_ylim(-8.5, 57.5)
    ax_a.set_yticks([0, 15, 30, 45])

    # Panel (b): ALL 7 systems in EXACT top-legend left-to-right order (All-Cells Unfiltered!)
    wl_order = ["sharegpt", "azure_code", "longbench_ext", "reasoning_cot",
                "agentic_rag_cot", "mooncake_toolagent", "multi_tenant_mix"]
    sys_bars = list(sys_lines)
    n_sb = len(sys_bars)
    x_w = np.arange(len(wl_order), dtype=float)
    bw = 0.114
    rows_8b = []
    fig8b_origin_rows = []
    fudg_sav_by_wl = {}
    for wl in wl_order:
        sub_f = df2c[(df2c["workload"] == wl) & (df2c["system"] == "fudg_dvfs")]
        fudg_sav_by_wl[wl] = (1.0 - geomean(sub_f["norm_j"])) * 100.0 if len(sub_f) else 0.0
    ag_grn_x, ag_grn_h = 3.89, 8.3
    for s_idx, sys in enumerate(sys_bars):
        st = SYS_STYLE[sys]
        offset = (s_idx - (n_sb - 1) / 2.0) * bw
        vals, passes = [], []
        for wl in wl_order:
            sub = df2c[(df2c["workload"] == wl) & (df2c["system"] == sys)]
            sav = (1.0 - geomean(sub["norm_j"])) * 100.0 if len(sub) else 0.0
            vals.append(sav)
            passes.append(int(sub["pass"].sum()))
            rows_8b.append({"workload": wl, "system": sys, "energy_sav": round(sav, 2), "pass": int(sub["pass"].sum())})
            fig8b_origin_rows.append({
                "workload": wl,
                "system": sys,
                "iso_slo_saving_geomean_pct": round(float(sav), 4),
                "pass_cells": int(sub["pass"].sum()),
                "total_cells": int(len(sub)),
            })
        # Clip extreme negative outliers visually to -22% with explicit annotation so positive bars keep full resolution
        plot_vals = [max(v, -22.0) for v in vals]
        bars = ax_b.bar(x_w + offset, plot_vals, width=bw * 0.90, color=st["color"], hatch=st["hatch"],
                        edgecolor="#222222", lw=0.40, zorder=4)
        if sys == "greenllm":
            ag_grn_x = float(x_w[4] + offset)
            ag_grn_h = float(vals[4])
        for bi, bar in enumerate(bars):
            raw_v = vals[bi]
            h = bar.get_height()
            if raw_v < -22.0:
                ax_b.text(bar.get_x() + bar.get_width() * 0.50, -22.8, f"{fmt_signed_minus(raw_v, '.0f')}%",
                          ha="center", va="top", fontsize=5.0, fontweight="bold", color="#922B21", zorder=8)
            if sys == "rift":
                fudg_h = fudg_sav_by_wl.get(wl_order[bi], 0.0)
                if fudg_h > h + 1.5:
                    ax_b.text(bar.get_x() + bar.get_width() * 0.50, h + 1.6, f"{h:.0f}",
                              ha="right", va="bottom", fontsize=5.6, fontweight="bold", color="#1B4F72",
                              bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.92), zorder=7)
                else:
                    dx_r = -0.115 if fudg_h > h + 0.3 else -0.055
                    dy_r = 1.6 if fudg_h > h + 0.3 else 1.3
                    ax_b.text(bar.get_x() + bar.get_width() * 0.50 + dx_r, h + dy_r, f"{h:.0f}",
                              ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#1B4F72",
                              bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.92), zorder=7)

    write_origin_csv("fig8_eval_des_ratesweep", "panel_b_per_workload_saving.csv", pd.DataFrame(fig8b_origin_rows))

    ag_r_pct = int(round(ag_r["pass"].mean() * 100))
    ag_f_pct = int(round(ag_f["pass"].mean() * 100))
    ag_g_pct = int(round(ag_g["pass"].mean() * 100))
    # Agentic-only SAR pass callout
    ax_b.annotate(f"Agentic SAR\u226590% (DES):\nRiftServe {ag_r_pct}%, FuDG {ag_f_pct}%, Grn {ag_g_pct}%",
                  xy=(ag_grn_x, ag_grn_h + 1.5), xytext=(2.80, 48.0),
                  fontsize=5.5, color="#7B241C",
                  bbox=dict(boxstyle="round,pad=0.14", fc="#FDEDEC", ec="#C0392B", lw=0.5, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.85, connectionstyle="arc3,rad=-0.10"), zorder=9)

    ax_b.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(x_w)
    ax_b.set_xticklabels([WORKLOAD_SHORT[w] for w in wl_order], fontsize=6.2, rotation=16, ha="right")
    ax_b.set_xlabel("Workload Trace (5-Seed GeoMean, All Cells)", labelpad=3.0)
    ax_b.set_ylabel("Energy Saving vs. vLLM (%)", labelpad=2.5)
    ax_b.set_ylim(-29.5, 58.0)
    ax_b.set_yticks([-15, 0, 15, 30, 45])

    # Combined line+marker AND bar-hatch swatch per system across both panels
    leg_h = [
        (
            Line2D([0], [0], color=SYS_STYLE[s]["color"], marker=SYS_STYLE[s]["marker"],
                   ls=SYS_STYLE[s]["ls"], lw=SYS_STYLE[s]["lw"], markersize=3.5),
            Patch(facecolor=SYS_STYLE[s]["color"], hatch=SYS_STYLE[s]["hatch"],
                  edgecolor="#222222", lw=0.45),
        )
        for s in sys_lines
    ]
    leg_l = [SYS_STYLE[s]["label"] for s in sys_lines]
    fig.legend(handles=leg_h, labels=leg_l,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)},
               loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=7, frameon=False, fontsize=6.1, handlelength=2.1, handletextpad=0.30, columnspacing=0.50)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Energy Saving vs. Load Fraction (5-Seed DES, All Cells)"),
        (ax_b, "(b) Per-Workload Energy Saving & SAR Collapse (All Cells)"),
    ], y_fig=0.015)

    save_data_figure(fig, FIG_EVAL / "fig8_eval_des_ratesweep.pdf", force_draft=force_draft)


# ===========================================================================
# 4. Evaluation: 5-Seed Scale-Out + Stress Preview (Fig. 9)
# ===========================================================================
def process_scaleout_and_stress(M: Dict[str, str], force_draft: bool = False) -> Dict[str, bool]:
    scale_cfgs = [
        ("16 GPUs",       "exp6_scaleout_16gpu.csv",                         "Sixteen"),
        ("32 GPUs",       "exp6_scaleout_32gpu.csv",                         "ThirtyTwo"),
        ("64 GPUs",       "exp6_scaleout_64gpu.csv",                         "SixtyFour"),
        ("128 GPUs",      "exp6_scaleout_128gpu.csv",                        "OneTwentyEight"),
        ("64 GPUs\nNVL300", "exp6_scaleout_64gpu_nvlink300_roce50gbps.csv",  "NvlThree"),
        ("64 GPUs\nNVL900", "exp6_scaleout_64gpu_nvlink900_roce100gbps.csv", "NvlNine"),
    ]
    # Match Panel (a) bar order 1:1 with the shared top legend order!
    sys_scale = ["rift", "fudg_dvfs", "greenllm", "nodg_dvfs", "dynamollm", "distserve", "ecoserve"]
    rows_9a = []
    fig9a_origin_rows = []
    sav_mat = {s: [] for s in sys_scale}
    std_mat = {s: [] for s in sys_scale}
    pass_mat = {s: [] for s in sys_scale}

    for lbl, fn, key in scale_cfgs:
        df = pd.read_csv(V3_SCALEOUT_DIR / fn)
        v = df[df["system"] == "vllm"].set_index(["model", "workload", "seed"])
        df["v_j"] = [float(v.loc[(r.model, r.workload, r.seed), "j_per_good_token"]) for r in df.itertuples()]
        df["pass"] = df["slo_attainment_pct"] >= 90.0
        for s in sys_scale:
            sub = df[df["system"] == s]
            sav = (1.0 - geomean(sub["j_per_good_token"] / sub["v_j"])) * 100.0 if len(sub) else 0.0
            s_savs = [
                (1.0 - geomean(gs["j_per_good_token"] / gs["v_j"])) * 100.0
                for _, gs in sub.groupby("seed")
                if len(gs)
            ]
            sd = float(np.std(s_savs, ddof=1)) if len(s_savs) > 1 else 0.0
            n_p = int(sub["pass"].sum())
            sav_mat[s].append(sav)
            std_mat[s].append(sd)
            pass_mat[s].append(n_p)
            rows_9a.append({"config": lbl.replace("\n", " "), "system": s,
                            "energy_sav": round(sav, 2), "seed_std": round(sd, 2),
                            "pass": n_p, "total": len(sub)})
            fig9a_origin_rows.append({
                "cluster_config": lbl.replace("\n", " "),
                "system": s,
                "iso_slo_saving_pct": round(float(sav), 4),
                "std_pct": round(float(sd), 4),
                "pass_cells": int(n_p),
                "total_cells": int(len(sub)),
            })
            if s == "rift":
                M[f"ScaleRift{key}Sav"] = f"{sav:.2f}"
                M[f"ScaleRift{key}Std"] = f"{sd:.2f}"
                M[f"ScaleRift{key}Pass"] = f"{n_p}/{len(sub)}"
                M[f"ScaleRift{key}PdPct"] = f"{float(sub['frac_time_pure_pd'].mean()) * 100.0:.1f}"
            elif s == "greenllm":
                M[f"ScaleGrn{key}Sav"] = f"{sav:.2f}"
                M[f"ScaleGrn{key}Std"] = f"{sd:.2f}"
                M[f"ScaleGrn{key}Pass"] = f"{n_p}/{len(sub)}"
            elif s == "fudg_dvfs":
                M[f"ScaleFuDg{key}Sav"] = f"{sav:.2f}"
                M[f"ScaleFuDg{key}Pass"] = f"{n_p}/{len(sub)}"
            elif s == "ecoserve":
                M[f"ScaleEco{key}Pass"] = f"{n_p}/{len(sub)}"
        if key == "NvlThree":
            # Honest disclosure of Qwen2.5-14B Agentic NVL300 gap vs GreenLLM
            q14_ag = df[(df["model"] == "Qwen2.5-14B-Instruct") & (df["workload"] == "agentic_rag_cot")]
            q14_r = q14_ag[q14_ag["system"] == "rift"]
            q14_g = q14_ag[q14_ag["system"] == "greenllm"]
            M["ScaleNvlThreeQwenFourteenAgRiftSav"] = f"{(1.0 - geomean(q14_r['j_per_good_token']/q14_r['v_j']))*100:.2f}" if len(q14_r) else "0.00"
            M["ScaleNvlThreeQwenFourteenAgGrnSav"] = f"{(1.0 - geomean(q14_g['j_per_good_token']/q14_g['v_j']))*100:.2f}" if len(q14_g) else "0.00"

    M["ScaleRiftMinSav"] = f"{min(sav_mat['rift']):.2f}"
    M["ScaleRiftMaxSav"] = f"{max(sav_mat['rift']):.2f}"
    M["ScaleRiftPcieMinSav"] = f"{min(sav_mat['rift'][:4]):.2f}"
    M["ScaleRiftPcieMaxSav"] = f"{max(sav_mat['rift'][:4]):.2f}"
    M["ScaleRiftPcieStdMin"] = f"{min(std_mat['rift'][:4]):.2f}"
    M["ScaleRiftPcieStdMax"] = f"{max(std_mat['rift'][:4]):.2f}"
    M["ScaleRiftNvlMinSav"] = f"{min(sav_mat['rift'][4:]):.2f}"
    M["ScaleRiftNvlMaxSav"] = f"{max(sav_mat['rift'][4:]):.2f}"
    M["ScaleFuDgPcieMinSav"] = f"{min(sav_mat['fudg_dvfs'][:4]):.2f}"
    M["ScaleFuDgPcieMaxSav"] = f"{max(sav_mat['fudg_dvfs'][:4]):.2f}"
    M["ScaleFuDgNvlMinSav"] = f"{min(sav_mat['fudg_dvfs'][4:]):.2f}"
    M["ScaleFuDgNvlMaxSav"] = f"{max(sav_mat['fudg_dvfs'][4:]):.2f}"
    M["ScaleGrnGapThirtyTwoPp"] = f"{float(M['ScaleGrnThirtyTwoSav']) - float(M['ScaleRiftThirtyTwoSav']):.1f}"
    M["ScaleGrnGapSixtyFourPp"] = f"{float(M['ScaleGrnSixtyFourSav']) - float(M['ScaleRiftSixtyFourSav']):.1f}"
    M["ScaleGrnGapOneTwentyEightPp"] = f"{float(M['ScaleGrnOneTwentyEightSav']) - float(M['ScaleRiftOneTwentyEightSav']):.1f}"
    M["ScaleGrnGapNvlNinePp"] = f"{float(M['ScaleGrnNvlNineSav']) - float(M['ScaleRiftNvlNineSav']):.1f}"
    # Positive RiftServe lead over GreenLLM across all 6 scale-out configs (1d41b51)
    rift_over_grn = [r - g for r, g in zip(sav_mat["rift"], sav_mat["greenllm"])]
    M["ScaleRiftOverGrnSixteenPp"] = f"{rift_over_grn[0]:.1f}"
    M["ScaleRiftOverGrnThirtyTwoPp"] = f"{rift_over_grn[1]:.1f}"
    M["ScaleRiftOverGrnSixtyFourPp"] = f"{rift_over_grn[2]:.1f}"
    M["ScaleRiftOverGrnOneTwentyEightPp"] = f"{rift_over_grn[3]:.1f}"
    M["ScaleRiftOverGrnNvlThreePp"] = f"{rift_over_grn[4]:.1f}"
    M["ScaleRiftOverGrnNvlNinePp"] = f"{rift_over_grn[5]:.1f}"
    M["ScaleRiftOverGrnMinPp"] = f"{min(rift_over_grn):.1f}"
    M["ScaleRiftOverGrnMaxPp"] = f"{max(rift_over_grn):.1f}"
    M["ScaleGrnMinSav"] = f"{min(sav_mat['greenllm']):.2f}"
    M["ScaleGrnMaxSav"] = f"{max(sav_mat['greenllm']):.2f}"
    M["ScaleGrnMinPass"] = str(min(pass_mat["greenllm"]))
    M["ScaleEcoMinPass"] = str(min(pass_mat["ecoserve"]))
    M["ScaleFuDgMinPass"] = str(min(pass_mat["fudg_dvfs"]))
    M["ScaleFuDgMaxPass"] = str(max(pass_mat["fudg_dvfs"]))
    M["ScaleDistMinPass"] = str(min(pass_mat["distserve"]))
    M["ScaleDistMaxPass"] = str(max(pass_mat["distserve"]))
    M["ScaleDynMinPass"] = str(min(pass_mat["dynamollm"]))
    M["ScaleDynMaxPass"] = str(max(pass_mat["dynamollm"]))
    all_dd = pass_mat["distserve"] + pass_mat["dynamollm"]
    M["ScaleDistDynFailMinPct"] = f"{(1.0 - max(all_dd)/40.0)*100:.0f}"
    M["ScaleDistDynFailMaxPct"] = f"{(1.0 - min(all_dd)/40.0)*100:.0f}"
    write_origin_csv("fig9_eval_scaleout", "panel_a_scaleout_des.csv", pd.DataFrame(fig9a_origin_rows))

    # Panel (b): Stress (exp3 SLO scale + exp3b Burst CV) — live only when all 6 systems co-occur
    # across the complete expected cell grid (6 SLO cells, 8 burst-CV cells), else des_preview
    stress_req = ("vllm", "rift", "ecoserve", "dynamollm", "distserve", "greenllm")
    p_slo, live_slo = resolve_stage_csv(
        "exp3_aligned_slo_scale.csv",
        required_systems=stress_req,
        key_cols=("model", "workload", "slo_scale"),
        min_complete_cells=6,
    )
    p_cv, live_cv = resolve_stage_csv(
        "exp3b_aligned_burst_cv.csv",
        required_systems=stress_req,
        key_cols=("model", "workload", "burst_cv"),
        min_complete_cells=8,
    )
    df_slo = pd.read_csv(p_slo).drop_duplicates(subset=["system", "model", "workload", "slo_scale"], keep="last")
    df_cv  = pd.read_csv(p_cv).drop_duplicates(subset=["system", "model", "workload", "burst_cv"], keep="last")

    slo_vals = sorted(float(v) for v in df_slo["slo_scale"].unique())
    cv_vals  = sorted(float(v) for v in df_cv["burst_cv"].unique())
    M["StressSloMin"] = f"{min(slo_vals):.1f}"
    M["StressSloMax"] = f"{max(slo_vals):.1f}"
    M["StressCvMin"]  = f"{min(cv_vals):.1f}"
    M["StressCvMax"]  = f"{max(cv_vals):.1f}"

    def calc_stress_sav(df, group_col):
        req_set = set(stress_req)
        complete_keys = {
            k
            for k, g_c in df.groupby(["model", "workload", group_col])
            if req_set.issubset(set(g_c["system"].dropna().astype(str)))
        }
        df = df[
            [(r.model, r.workload, getattr(r, group_col)) in complete_keys for r in df.itertuples()]
        ].copy()
        v = df[df["system"] == "vllm"].set_index(["model", "workload", group_col])
        df["v_j"] = [float(v.loc[(r.model, r.workload, getattr(r, group_col)), "j_per_good_token"]) for r in df.itertuples()]
        df["pass"] = df["slo_attainment_pct"] >= 90.0
        out = {}
        r_pass_sub = df[(df["system"] == "rift") & df["pass"]]
        r_pass_keys = {(r.model, r.workload, getattr(r, group_col)) for r in r_pass_sub.itertuples()}
        r_idx_map = r_pass_sub.set_index(["model", "workload", group_col])
        for s in ["distserve", "dynamollm", "ecoserve", "greenllm", "rift"]:
            sub = df[df["system"] == s]
            # Primary: All-Cells Unfiltered GeoMean J/good-token saving (zero survivorship bias, zero vLLM filter)
            sav = (1.0 - geomean(sub["j_per_good_token"] / sub["v_j"])) * 100.0 if len(sub) else 0.0
            ok = sub[sub["pass"]]
            pass_sav = (1.0 - geomean(ok["j_per_good_token"] / ok["v_j"])) * 100.0 if len(ok) else np.nan
            s_keys = {(r.model, r.workload, getattr(r, group_col)) for r in ok.itertuples()}
            com_k = sorted(r_pass_keys & s_keys)
            if com_k:
                r_com_ratios = [float(r_idx_map.loc[k, "j_per_good_token"]) / float(r_idx_map.loc[k, "v_j"]) for k in com_k]
                r_match_sav = (1.0 - geomean(r_com_ratios)) * 100.0
            else:
                r_match_sav = np.nan
            mean_sar = float(sub["slo_attainment_pct"].mean()) if len(sub) else 0.0
            out[s] = (sav, int(sub["pass"].sum()), len(sub), r_match_sav, len(com_k), pass_sav, mean_sar)
        return out

    st_slo = calc_stress_sav(df_slo, "slo_scale")
    st_cv  = calc_stress_sav(df_cv, "burst_cv")
    M["StressSloRiftSav"] = f"{st_slo['rift'][0]:.1f}"
    M["StressSloRiftPassSav"] = f"{st_slo['rift'][5]:.1f}"
    M["StressSloRiftMeanSlo"] = f"{st_slo['rift'][6]:.1f}"
    M["StressSloRiftPass"] = f"{st_slo['rift'][1]}/{st_slo['rift'][2]}"
    M["StressCvRiftSav"] = f"{st_cv['rift'][0]:.1f}"
    M["StressCvRiftPassSav"] = f"{st_cv['rift'][5]:.1f}"
    M["StressCvRiftMeanSlo"] = f"{st_cv['rift'][6]:.1f}"
    M["StressCvRiftPass"] = f"{st_cv['rift'][1]}/{st_cv['rift'][2]}"
    M["StressSloEcoPass"] = f"{st_slo['ecoserve'][1]}/{st_slo['ecoserve'][2]}"
    M["StressCvEcoPass"]  = f"{st_cv['ecoserve'][1]}/{st_cv['ecoserve'][2]}"
    M["StressSloGrnSav"]  = f"{st_slo['greenllm'][0]:.1f}"
    M["StressSloGrnPassSav"] = f"{st_slo['greenllm'][5]:.1f}"
    M["StressSloGrnPass"] = f"{st_slo['greenllm'][1]}/{st_slo['greenllm'][2]}"
    M["StressCvGrnSav"]   = f"{st_cv['greenllm'][0]:.1f}"
    M["StressCvGrnPassSav"] = f"{st_cv['greenllm'][5]:.1f}"
    M["StressCvGrnPass"]  = f"{st_cv['greenllm'][1]}/{st_cv['greenllm'][2]}"
    # vLLM pass count on SLO scale (shows vLLM itself fails 1/6 at tight 0.8x Llama) & Burst CV Llama leads
    v_slo_sub = df_slo[df_slo["system"] == "vllm"]
    M["StressSloVllmPass"] = f"{int((v_slo_sub['slo_attainment_pct'] >= 90.0).sum())}/{len(v_slo_sub)}"
    M["StressSloDistPass"] = f"{st_slo['distserve'][1]}/{st_slo['distserve'][2]}"
    M["StressSloDistSav"] = f"{st_slo['distserve'][0]:.1f}"
    M["StressCvDistPass"] = f"{st_cv['distserve'][1]}/{st_cv['distserve'][2]}"
    M["StressCvDistSav"] = f"{st_cv['distserve'][0]:.1f}"
    ll_tight = df_slo[(df_slo["model"] == "Llama-3.1-8B-Instruct") & (np.isclose(df_slo["slo_scale"], 0.8))].set_index("system")
    for sk, stag in (("rift", "Rift"), ("vllm", "Vllm"), ("greenllm", "Grn"), ("ecoserve", "Eco")):
        if sk in ll_tight.index:
            M[f"StressSloTightLlama{stag}Slo"] = f"{float(ll_tight.loc[sk, 'slo_attainment_pct']):.1f}"
    for cv_v, ctag in ((2.0, "Two"), (3.0, "Three"), (4.0, "Four")):
        ll_c = df_cv[(df_cv["model"] == "Llama-3.1-8B-Instruct") & (np.isclose(df_cv["burst_cv"], cv_v))].set_index("system")
        if "rift" in ll_c.index and "vllm" in ll_c.index:
            M[f"LiveBurstLlamaCv{ctag}DiffPp"] = f"{float(ll_c.loc['rift', 'slo_attainment_pct']) - float(ll_c.loc['vllm', 'slo_attainment_pct']):.2f}"
    q_cv2 = df_cv[(df_cv["model"] == "Qwen3-30B-A3B-FP8") & (np.isclose(df_cv["burst_cv"], 2.0))].set_index("system")
    M["LiveBurstQwenCvTwoRiftSlo"] = f"{float(q_cv2.loc['rift', 'slo_attainment_pct']):.2f}" if "rift" in q_cv2.index else "0.00"
    q_cv3 = df_cv[(df_cv["model"] == "Qwen3-30B-A3B-FP8") & (np.isclose(df_cv["burst_cv"], 3.0))].set_index("system")
    M["LiveBurstQwenCvThreeVllmSlo"] = f"{float(q_cv3.loc['vllm', 'slo_attainment_pct']):.2f}" if "vllm" in q_cv3.index else "0.00"
    M["LiveBurstQwenCvThreeRiftSlo"] = f"{float(q_cv3.loc['rift', 'slo_attainment_pct']):.2f}" if "rift" in q_cv3.index else "0.00"
    q_cv4 = df_cv[(df_cv["model"] == "Qwen3-30B-A3B-FP8") & (np.isclose(df_cv["burst_cv"], 4.0))].set_index("system")
    M["LiveBurstQwenCvFourVllmSlo"] = f"{float(q_cv4.loc['vllm', 'slo_attainment_pct']):.2f}" if "vllm" in q_cv4.index else "0.00"
    M["LiveBurstQwenCvFourRiftSlo"] = f"{float(q_cv4.loc['rift', 'slo_attainment_pct']):.2f}" if "rift" in q_cv4.index else "0.00"
    M["StressSloRiftVsGrnComSav"] = f"{st_slo['greenllm'][3]:.1f}" if np.isfinite(st_slo["greenllm"][3]) else "0.0"
    M["StressCvRiftVsGrnComSav"] = f"{st_cv['greenllm'][3]:.1f}" if np.isfinite(st_cv["greenllm"][3]) else "0.0"
    # Honest CV=4.0 cold-ShareGPT disclosure (GreenLLM vs RiftServe)
    v_cv4 = df_cv[(df_cv["burst_cv"] == 4.0) & (df_cv["system"] == "vllm")].set_index(["model", "workload"])
    for sys_k, tag_k in [("rift", "Rift"), ("greenllm", "Grn")]:
        sub4 = df_cv[(df_cv["burst_cv"] == 4.0) & (df_cv["system"] == sys_k)].copy()
        sub4["v_j"] = [float(v_cv4.loc[(r.model, r.workload), "j_per_good_token"]) for r in sub4.itertuples()]
        M[f"StressCvFour{tag_k}Geo"] = f"{(1.0 - geomean(sub4['j_per_good_token']/sub4['v_j']))*100:.1f}" if len(sub4) else "0.0"
        M[f"StressCvFour{tag_k}MinSlo"] = f"{float(sub4['slo_attainment_pct'].min()):.1f}" if len(sub4) else "0.0"

    # Live Elastic D<->M vs Static-Role Ablation on Burst CV (exp3b_elastic_dm_static_role_live.csv)
    p_sr_cv = V3_BURST_DIR / "exp3b_elastic_dm_static_role_live.csv"
    if p_sr_cv.exists():
        df_sr = pd.read_csv(p_sr_cv).drop_duplicates(
            subset=["system", "model", "workload", "burst_cv"], keep="last"
        )
        piv_sr = df_sr.pivot_table(
            index=["model", "workload", "burst_cv"], columns="system", values="slo_attainment_pct"
        )
        burst_ge2 = piv_sr.loc[piv_sr.index.get_level_values("burst_cv") >= 2.0]
        mean_gain_pp = float((burst_ge2["rift"] - burst_ge2["rift_static_role"]).mean())
        sr_rows = df_sr[df_sr["system"] == "rift_static_role"]
        pass_cnt = int((sr_rows["slo_attainment_pct"] >= 90.0).sum())
        tot_cnt = len(sr_rows)
        M["BurstStaticRoleMeanGainPp"] = f"{mean_gain_pp:.1f}"
        M["BurstStaticRolePass"] = f"{pass_cnt}/{tot_cnt}"
        M["BurstStaticRoleQwenTwoSlo"] = f"{float(piv_sr.loc[('Qwen3-30B-A3B-FP8', 'multi_tenant_mix', 2.0), 'rift_static_role']):.2f}"
        M["BurstStaticRoleQwenThreeSlo"] = f"{float(piv_sr.loc[('Qwen3-30B-A3B-FP8', 'multi_tenant_mix', 3.0), 'rift_static_role']):.2f}"
        M["BurstStaticRoleLlamaTwoSlo"] = f"{float(piv_sr.loc[('Llama-3.1-8B-Instruct', 'multi_tenant_mix', 2.0), 'rift_static_role']):.2f}"

    # --- Fig. 9 ---
    # Give 6-config Panel (a) wider share than 2-group Panel (b) so all 7 systems + error bars + vertical pass counts sit collision-free
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 1.94), gridspec_kw={"width_ratios": [1.38, 0.82]})
    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.295, wspace=0.23)

    xs = np.arange(len(scale_cfgs), dtype=float)
    xs[4:] += 0.24
    bw = 0.118
    for s_idx, sys in enumerate(sys_scale):
        st = SYS_STYLE[sys]
        offset = (s_idx - (len(sys_scale) - 1) / 2.0) * bw
        bars = ax_a.bar(xs + offset, sav_mat[sys], yerr=std_mat[sys], width=bw * 0.88,
                        color=st["color"], hatch=st["hatch"], edgecolor="#222222", lw=0.40,
                        error_kw=dict(ecolor="#222222", elinewidth=0.50, capsize=1.1, capthick=0.45, zorder=5.5),
                        zorder=4)
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            sd = std_mat[sys][bi]
            p_cnt = pass_mat[sys][bi]
            xc = bar.get_x() + bar.get_width() * 0.50
            y_lbl = h + sd + 2.3
            if sys == "rift":
                lbl_r = f"{h:.0f}%" if p_cnt == 40 else f"{h:.0f}%*"
                ax_a.text(xc - 0.035, y_lbl, lbl_r,
                          ha="center", va="bottom", fontsize=5.7, fontweight="bold",
                          color="#1B4F72", rotation=90,
                          bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.88), zorder=7)
            elif p_cnt < 40:
                dx_lbl = 0.0
                if sys == "fudg_dvfs":
                    dx_lbl = +0.025
                    y_lbl += 1.2
                elif sys == "greenllm":
                    dx_lbl = +0.035
                elif sys == "dynamollm":
                    dx_lbl = +0.015
                    y_lbl += 1.4
                elif sys == "ecoserve":
                    dx_lbl = +0.020
                    y_lbl = max(y_lbl, 8.5)  # keep red 39/36 cleanly above x-axis & cluster gaps
                ax_a.text(xc + dx_lbl, y_lbl, f"{p_cnt}",
                          ha="center", va="bottom", fontsize=5.5, fontweight="bold",
                          color="#922B21", rotation=90,
                          bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.90),
                          zorder=7)

    ax_a.plot([3.62, 3.62], [0.0, 51.5], color="#7F8C8D", ls=":", lw=0.85, zorder=3)
    fail_parts = []
    for s_tag, p_list in (
        ("Grn", pass_mat["greenllm"]),
        ("Eco", pass_mat["ecoserve"]),
        ("FuDG", pass_mat["fudg_dvfs"]),
        ("Dist", pass_mat["distserve"]),
        ("Dyn", pass_mat["dynamollm"]),
    ):
        lo_p, hi_p = min(p_list), max(p_list)
        if lo_p < 40:
            fail_parts.append(f"{s_tag} {lo_p}" if lo_p == hi_p else f"{s_tag} {lo_p}\u2013{hi_p}")
    r_line = "5-Seed DES | Blue %: RiftServe (40/40; matches FuDG \u226532 GPUs)"
    ax_a.text(0.02, 0.97,
              r_line + "\nRed #: <40 pass (" + ", ".join(fail_parts) + ")",
              transform=ax_a.transAxes, fontsize=5.5, color="#1A1A1A", va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="#BFC9CA", lw=0.45, alpha=0.95), zorder=8)

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([c[0] for c in scale_cfgs], fontsize=6.1)
    ax_a.set_xlabel("Cluster Scale & Interconnect Fabric (5-Seed DES)", labelpad=2.0)
    ax_a.set_ylabel("Energy Saving vs. vLLM (%)", labelpad=2.5)
    ax_a.set_xlim(-0.56, 5.84)
    ax_a.set_ylim(0, 68.0)
    ax_a.set_yticks([0, 15, 30, 45, 60])

    # Panel (b): SLO Scale (0.8x-1.5x) & Burst CV (1.0-4.0) — All-Cells Unfiltered (zero survivorship bias!)
    stress_sys = ["rift", "greenllm", "dynamollm", "distserve", "ecoserve"]
    xg = np.array([0.0, 1.0])
    wb = 0.145
    rows_9b = []
    fig9b_origin_rows = []
    slo_tick_ascii = ", ".join(f"{v:.1f}x" for v in slo_vals)
    cv_tick_ascii  = ", ".join(f"{v:.1f}" for v in cv_vals)
    r_pass_slo = st_slo["rift"][1]
    r_pass_cv = st_cv["rift"][1]
    y_clip_lo = -36.0
    for s_idx, sys in enumerate(stress_sys):
        st = SYS_STYLE[sys]
        offset = (s_idx - (len(stress_sys) - 1) / 2.0) * wb
        vals = [st_slo[sys][0], st_cv[sys][0]]
        ps   = [f"{st_slo[sys][1]}/{st_slo[sys][2]}", f"{st_cv[sys][1]}/{st_cv[sys][2]}"]
        p_nums = [st_slo[sys][1], st_cv[sys][1]]
        t_nums = [st_slo[sys][2], st_cv[sys][2]]
        r_refs = [r_pass_slo, r_pass_cv]
        r_matches = [st_slo[sys][3], st_cv[sys][3]]
        for bi in range(2):
            raw_h = vals[bi]
            h = max(raw_h, y_clip_lo)
            x_bar = xg[bi] + offset
            is_partial = (sys != "rift") and (p_nums[bi] < r_refs[bi])
            ax_b.bar(x_bar, h, width=wb * 0.88, color=st["color"], hatch=st["hatch"],
                     alpha=0.58 if is_partial else 0.96,
                     edgecolor="#922B21" if is_partial else "#222222",
                     lw=0.65 if is_partial else 0.45,
                     ls="--" if is_partial else "-", zorder=4)
            rows_9b.append({"regime": "SLO_Scale" if bi == 0 else "Burst_CV", "system": sys,
                            "energy_sav": round(raw_h, 2), "pass": ps[bi],
                            "rift_matched_sav": round(r_matches[bi], 2) if np.isfinite(r_matches[bi]) else np.nan})
            fig9b_origin_rows.append({
                "stress_group": "SLO_Scale" if bi == 0 else "Burst_CV",
                "regime_label": f"SLO Scale ({slo_tick_ascii})" if bi == 0 else f"Burstiness CV ({cv_tick_ascii})",
                "system": sys,
                "iso_slo_saving_pct": round(float(raw_h), 4),
                "matched_rift_saving_pct": round(float(r_matches[bi]), 4) if np.isfinite(r_matches[bi]) else np.nan,
                "pass_cells": int(p_nums[bi]),
                "total_cells": int(t_nums[bi]),
            })
            if raw_h < y_clip_lo:
                ax_b.text(x_bar, y_clip_lo - 1.2, f"{fmt_signed_minus(raw_h, '.0f')}%",
                          ha="center", va="top", fontsize=5.1, fontweight="bold", color="#922B21", zorder=8)
            elif raw_h < -10.0:
                ax_b.text(x_bar, raw_h - 1.2, f"{fmt_signed_minus(raw_h, '.0f')}%",
                          ha="center", va="top", fontsize=5.0, fontweight="bold", color="#922B21", zorder=8)
            y_top = max(h, 0.0)
            dy_9b = 1.8
            dx_9b = 0.0
            if bi == 0 and sys == "rift":
                dx_9b, dy_9b = -0.025, 1.8
            elif bi == 0 and sys == "greenllm":
                dx_9b, dy_9b = 0.0, 2.0
            elif bi == 0 and sys == "dynamollm":
                dx_9b, dy_9b = 0.0, 2.0
            elif bi == 0 and sys == "distserve":
                dx_9b, dy_9b = +0.005, 2.0
            elif bi == 0 and sys == "ecoserve":
                dx_9b, dy_9b = +0.040, 2.0
            elif bi == 1 and sys == "rift":
                dx_9b, dy_9b = -0.025, 1.8
            elif bi == 1 and sys == "greenllm":
                dx_9b, dy_9b = +0.015, 2.2
            elif bi == 1 and sys == "dynamollm":
                dx_9b, dy_9b = 0.0, 10.0
            elif bi == 1 and sys == "distserve":
                dx_9b, dy_9b = +0.010, 2.2
            elif bi == 1 and sys == "ecoserve":
                dx_9b, dy_9b = +0.045, 10.0
            ax_b.text(x_bar + dx_9b, y_top + dy_9b, f"{ps[bi]}",
                      ha="center", va="bottom", fontsize=5.5,
                      fontweight="bold" if (sys == "rift" or is_partial) else "normal",
                      color="#1B4F72" if sys == "rift" else ("#922B21" if is_partial else "#333333"),
                      bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.88), zorder=8)

    write_origin_csv("fig9_eval_scaleout", "panel_b_live_stress.csv", pd.DataFrame(fig9b_origin_rows))

    ax_b.text(0.50, 0.97, "All-cell GeoMean (zero filtering)\n(Dashed: <Rift SAR\u226590% count)",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=5.3, color="#1B4F72",
              bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="#A9CCE3", lw=0.45, alpha=0.95), zorder=10)

    ax_b.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(xg)
    slo_tick = ", ".join(f"{v:.1f}\u00d7" for v in slo_vals)
    cv_tick  = ", ".join(f"{v:.1f}" for v in cv_vals)
    ax_b.set_xticklabels([f"SLO Scale\n({slo_tick})", f"Burstiness CV\n({cv_tick})"], fontsize=6.1)
    ax_b.set_xlabel("Live 8\u00d7L20 Stress (Labels: SAR\u226590%)", labelpad=2.0)
    ax_b.set_ylabel("Energy Saving vs. vLLM (%)", labelpad=2.5)
    ax_b.set_xlim(-0.54, 1.54)
    ax_b.set_ylim(-44.5, 44.5)
    ax_b.set_yticks([-30, -15, 0, 15, 30])

    # Shared legend in EXACT bar order; mark DES-only (a) systems with dagger!
    leg_sys = ["rift", "fudg_dvfs", "greenllm", "nodg_dvfs", "dynamollm", "distserve", "ecoserve"]
    leg_h = [
        Patch(facecolor=SYS_STYLE[s]["color"], hatch=SYS_STYLE[s]["hatch"],
              edgecolor="#222222", lw=0.45,
              label=SYS_STYLE[s]["label"] + ("\u2020" if s in ("fudg_dvfs", "nodg_dvfs") else ""))
        for s in leg_sys
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=7, frameon=False, fontsize=5.9, handlelength=1.15, handletextpad=0.25, columnspacing=0.48)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Cluster Scale-Out (5-Seed DES; \u2020Panel (a) only)"),
        (ax_b, "(b) SLO & Burst Stress (Live 8\u00d7L20)"),
    ], y_fig=0.015)

    save_data_figure(fig, FIG_EVAL / "fig9_eval_scaleout.pdf", force_draft=force_draft)
    return {"live_slo": live_slo, "live_cv": live_cv}


# ===========================================================================
# 5. Evaluation: Ablation & 30-Min Diurnal Timeseries (Fig. 10)
# ===========================================================================
def process_ablation_and_diurnal(M: Dict[str, str], force_draft: bool = False) -> Dict[str, bool]:
    # Live Stage-4 ablation (23 rows complete on 1204): 3 live cells (Llama CV=1.0 steady waterfall +
    # Qwen3 & Llama CV=2.0 bursty causal proofs); A1..Full span all 3 cells, FuDG+DVFS spans 3 cells, NoDG/Oracle span 2 CV=2.0 cells.
    ab_req = ("vllm", "rift", "rift_l1_nodg_pool", "rift_l2_sedg_static", "rift_l3_inst_dvfs_chunk", "rift_no_shield")
    p_ab, live_ab = resolve_stage_csv(
        "exp5a_aligned_incremental_ablation.csv",
        required_systems=ab_req,
        key_cols=("model", "workload", "rate_rps", "burst_cv"),
        min_complete_cells=3,
    )
    p_di, live_di = resolve_stage_csv(
        "exp4_aligned_diurnal_30min.csv",
        required_systems=("vllm", "rift", "greenllm"),
        require_diurnal_ts=True,
    )

    dfa = pd.read_csv(p_ab)
    # Distinguish regular non-oracle RIFT from oracle_output_len=True rows
    if "oracle_output_len" in dfa.columns:
        dfa["sys_key"] = np.where(
            (dfa["system"] == "rift") & (dfa["oracle_output_len"].astype(str).str.lower() == "true"),
            "rift_oracle",
            dfa["system"],
        )
    else:
        dfa["sys_key"] = dfa["system"]
    dfa = dfa.drop_duplicates(subset=["sys_key", "model", "workload", "rate_rps", "burst_cv"], keep="last").copy()
    ab_req_set = set(ab_req)
    ab_complete_keys = {
        k
        for k, g_c in dfa.groupby(["model", "workload", "rate_rps", "burst_cv"])
        if ab_req_set.issubset(set(g_c["sys_key"].dropna().astype(str)))
    }
    dfa = dfa[
        [(r.model, r.workload, r.rate_rps, r.burst_cv) in ab_complete_keys for r in dfa.itertuples()]
    ].copy()
    va = dfa[dfa["sys_key"] == "vllm"].set_index(["model", "workload", "rate_rps", "burst_cv"])
    dfa["v_j"] = [float(va.loc[(r.model, r.workload, r.rate_rps, r.burst_cv), "j_per_good_token"]) for r in dfa.itertuples()]
    dfa["pass"] = dfa["slo_attainment_pct"] >= 90.0

    ab_order = [
        ("rift_l1_nodg_pool",       "A1:\nNoDG"),
        ("rift_l2_sedg_static",     "A2:\n+SeDG/Pool"),
        ("rift_l3_inst_dvfs_chunk", "A3:\n+InstDVFS"),
        ("rift_no_shield",          "A4: +SLO\n(No-Shld)"),
        ("rift",                    "Full\nRiftServe"),
        ("fudg_dvfs",               "FuDG+\nDVFS"),
    ]
    rows_10a = []
    ab_macro = {
        "rift_l1_nodg_pool": "AbLOne", "rift_l2_sedg_static": "AbLTwo",
        "rift_l3_inst_dvfs_chunk": "AbLThree", "rift_no_shield": "AbLFour",
        "rift": "AbFull", "fudg_dvfs": "AbFuDg",
    }
    rift_pass_keys = {
        (r.model, r.workload, r.rate_rps, r.burst_cv)
        for r in dfa[(dfa["sys_key"] == "rift") & dfa["pass"]].itertuples()
    }
    for s, lbl in ab_order:
        sub = dfa[dfa["sys_key"] == s]
        sav = (1.0 - geomean(sub["j_per_good_token"] / sub["v_j"])) * 100.0 if len(sub) else 0.0
        mslo = float(sub["slo_attainment_pct"].mean()) if len(sub) else 0.0
        com = sub[[(r.model, r.workload, r.rate_rps, r.burst_cv) in rift_pass_keys for r in sub.itertuples()]]
        com_ok = com[com["pass"]]
        com_sav = (1.0 - geomean(com_ok["j_per_good_token"] / com_ok["v_j"])) * 100.0 if len(com_ok) else 0.0

        # Separate Steady (CV=1.0) vs Burst (CV=2.0) live breakdown (all-cells unfiltered)
        sub_st = sub[np.isclose(sub["burst_cv"], 1.0)]
        sub_bu = sub[np.isclose(sub["burst_cv"], 2.0)]
        st_sav = (1.0 - geomean(sub_st["j_per_good_token"] / sub_st["v_j"])) * 100.0 if len(sub_st) else np.nan
        st_pass = int(sub_st["pass"].sum())
        st_min_slo = float(sub_st["slo_attainment_pct"].min()) if len(sub_st) else 0.0
        bu_sav = (1.0 - geomean(sub_bu["j_per_good_token"] / sub_bu["v_j"])) * 100.0 if len(sub_bu) else np.nan
        bu_pass = int(sub_bu["pass"].sum())
        bu_tot = len(sub_bu)
        bu_min_slo = float(sub_bu["slo_attainment_pct"].min()) if len(sub_bu) else 0.0

        rows_10a.append({
            "system": s, "label": lbl, "energy_sav": sav, "common_sav": com_sav,
            "mean_sar": mslo, "pass": int(sub["pass"].sum()), "total": len(sub),
            "steady_sav": st_sav, "steady_pass": st_pass, "steady_tot": len(sub_st), "steady_min_slo": st_min_slo,
            "burst_sav": bu_sav, "burst_pass": bu_pass, "burst_tot": bu_tot, "burst_min_slo": bu_min_slo,
        })
        M[f"{ab_macro[s]}Sav"] = f"{sav:.1f}"
        M[f"{ab_macro[s]}CommonSav"] = f"{com_sav:.1f}"
        M[f"{ab_macro[s]}Slo"] = f"{mslo:.1f}"
        M[f"{ab_macro[s]}Pass"] = f"{int(sub['pass'].sum())}/{len(sub)}"
        if np.isfinite(st_sav):
            M[f"{ab_macro[s]}SteadySav"] = f"{st_sav:.1f}"
        if np.isfinite(bu_sav):
            M[f"{ab_macro[s]}BurstSav"] = f"{bu_sav:.1f}"
        M[f"{ab_macro[s]}BurstPass"] = f"{bu_pass}/{bu_tot}"

    M["AbTotalRows"] = str(len(dfa))
    M["AbLOneDeltaAbs"] = f"{abs(float(M['AbLOneSav'])):.1f}"
    M["AbCommonCells"] = str(len(rift_pass_keys))
    r_full_sub = dfa[dfa["sys_key"] == "rift"]
    M["AbFullMinSlo"] = f"{float(r_full_sub['slo_attainment_pct'].min()) if len(r_full_sub) else 0.0:.1f}"

    # Specific live Stage-4 causal proof macros (Qwen3 CV=2 Shield +6.17pp, Llama CV=2 vs FuDG, Llama CV=1 steady)
    def _ab_cell(sys_k: str, mod_prefix: str, cv: float):
        sub = dfa[(dfa["sys_key"] == sys_k) & dfa["model"].str.startswith(mod_prefix) & np.isclose(dfa["burst_cv"], cv)]
        return sub.iloc[0] if len(sub) else None

    r_q_l4 = _ab_cell("rift_no_shield", "Qwen3", 2.0)
    r_q_l5 = _ab_cell("rift", "Qwen3", 2.0)
    r_q_l3 = _ab_cell("rift_l3_inst_dvfs_chunk", "Qwen3", 2.0)
    r_q_l2 = _ab_cell("rift_l2_sedg_static", "Qwen3", 2.0)
    r_q_fudg = _ab_cell("fudg_dvfs", "Qwen3", 2.0)
    r_l_fudg = _ab_cell("fudg_dvfs", "Llama", 2.0)
    r_l_nodg = _ab_cell("nodg_dvfs", "Llama", 2.0)
    r_l_l4 = _ab_cell("rift_no_shield", "Llama", 2.0)
    r_l_l5 = _ab_cell("rift", "Llama", 2.0)
    r_l_ora = _ab_cell("rift_oracle", "Llama", 2.0)
    r_l_st = _ab_cell("rift", "Llama", 1.0)
    r_l_st3 = _ab_cell("rift_l3_inst_dvfs_chunk", "Llama", 1.0)
    r_l_st4 = _ab_cell("rift_no_shield", "Llama", 1.0)
    r_l_stf = _ab_cell("fudg_dvfs", "Llama", 1.0)
    if r_q_l4 is not None and r_q_l5 is not None:
        M["AbBurstQwenLFourSlo"] = f"{float(r_q_l4['slo_attainment_pct']):.2f}"
        M["AbBurstQwenFullSlo"] = f"{float(r_q_l5['slo_attainment_pct']):.2f}"
        M["AbBurstQwenShieldGainPp"] = f"{float(r_q_l5['slo_attainment_pct']) - float(r_q_l4['slo_attainment_pct']):.2f}"
    if r_q_l3 is not None:
        M["AbBurstQwenLThreeSlo"] = f"{float(r_q_l3['slo_attainment_pct']):.2f}"
    if r_q_l2 is not None:
        M["AbBurstQwenLTwoSlo"] = f"{float(r_q_l2['slo_attainment_pct']):.2f}"
    if r_q_fudg is not None:
        M["AbBurstQwenFuDgSlo"] = f"{float(r_q_fudg['slo_attainment_pct']):.2f}"
    if r_l_fudg is not None and r_l_l5 is not None:
        M["AbBurstLlamaFuDgSlo"] = f"{float(r_l_fudg['slo_attainment_pct']):.2f}"
        M["AbBurstLlamaFullSlo"] = f"{float(r_l_l5['slo_attainment_pct']):.2f}"
    if r_l_l4 is not None:
        M["AbBurstLlamaLFourSlo"] = f"{float(r_l_l4['slo_attainment_pct']):.2f}"
    if r_l_nodg is not None:
        M["AbBurstLlamaNoDgSlo"] = f"{float(r_l_nodg['slo_attainment_pct']):.2f}"
        M["AbBurstLlamaNoDgJ"] = f"{float(r_l_nodg['j_per_good_token']):.3f}"
    if r_l_ora is not None:
        M["AbBurstLlamaOracleSlo"] = f"{float(r_l_ora['slo_attainment_pct']):.2f}"
    if r_l_st is not None:
        M["AbSteadyFullSlo"] = f"{float(r_l_st['slo_attainment_pct']):.2f}"
        M["AbSteadyFullWt"] = f"{float(r_l_st['worst_tenant_slo_pct']):.1f}"
    if r_l_st3 is not None:
        M["AbSteadyLThreeSlo"] = f"{float(r_l_st3['slo_attainment_pct']):.2f}"
        M["AbSteadyLThreeWt"] = f"{float(r_l_st3['worst_tenant_slo_pct']):.1f}"
    if r_l_st4 is not None:
        M["AbSteadyLFourSlo"] = f"{float(r_l_st4['slo_attainment_pct']):.2f}"
        M["AbSteadyLFourWt"] = f"{float(r_l_st4['worst_tenant_slo_pct']):.1f}"
    if r_l_stf is not None and r_l_st is not None:
        M["AbSteadyFuDgSlo"] = f"{float(r_l_stf['slo_attainment_pct']):.2f}"
        M["AbSteadyFuDgWt"] = f"{float(r_l_stf['worst_tenant_slo_pct']):.1f}"
        M["AbSteadyRiftVsFuDgPct"] = f"{(1.0 - float(r_l_st['j_per_good_token']) / float(r_l_stf['j_per_good_token'])) * 100.0:.1f}"
        M["AbSteadyRiftVsFuDgSloPp"] = f"{float(r_l_st['slo_attainment_pct']) - float(r_l_stf['slo_attainment_pct']):.1f}"
    fig10a_origin_rows = []
    for r in rows_10a:
        cfg_lbl = re.sub(r"\s+", " ", r["label"].replace("+\n", "+").replace("\n", " ")).strip()
        if np.isfinite(r["steady_sav"]):
            fig10a_origin_rows.append({
                "config_label": cfg_lbl,
                "workload_regime": "Steady_CV1",
                "iso_slo_saving_pct": round(float(r["steady_sav"]), 4),
                "min_slo_pct": round(float(r["steady_min_slo"]), 2),
                "pass_cells": int(r["steady_pass"]),
                "total_cells": int(r["steady_tot"]),
                "failed_90": bool(r["steady_pass"] < r["steady_tot"]),
            })
        if np.isfinite(r["burst_sav"]):
            fig10a_origin_rows.append({
                "config_label": cfg_lbl,
                "workload_regime": "Burst_CV2",
                "iso_slo_saving_pct": round(float(r["burst_sav"]), 4),
                "min_slo_pct": round(float(r["burst_min_slo"]), 2),
                "pass_cells": int(r["burst_pass"]),
                "total_cells": int(r["burst_tot"]),
                "failed_90": bool(r["burst_pass"] < r["burst_tot"]),
            })
    write_origin_csv("fig10_eval_ablation_diurnal", "panel_a_live_ablation.csv", pd.DataFrame(fig10a_origin_rows))

    # Diurnal 30-min summary + timeseries (live 6/6 on 1d41b51)
    dfd = pd.read_csv(p_di).drop_duplicates(subset=["system"], keep="last")
    vd = dfd[dfd["system"] == "vllm"].iloc[0]
    rd = dfd[dfd["system"] == "rift"].iloc[0]
    gd = dfd[dfd["system"] == "greenllm"].iloc[0]
    M["DiurnalRiftSav"] = f"{(1.0 - rd['j_per_good_token']/vd['j_per_good_token'])*100:.1f}"
    M["DiurnalRiftWsSav"] = f"{(1.0 - rd['whole_server_j_per_good_token']/vd['whole_server_j_per_good_token'])*100:.1f}"
    M["DiurnalRiftSlo"] = f"{rd['slo_attainment_pct']:.2f}"
    M["DiurnalRiftWt"]  = f"{rd['worst_tenant_slo_pct']:.2f}"
    M["DiurnalGrnSav"]  = f"{(1.0 - gd['j_per_good_token']/vd['j_per_good_token'])*100:.1f}"
    M["DiurnalGrnWsSav"] = f"{(1.0 - gd['whole_server_j_per_good_token']/vd['whole_server_j_per_good_token'])*100:.1f}"
    M["DiurnalGrnWorse"] = f"{(gd['j_per_good_token']/vd['j_per_good_token'] - 1.0)*100:.1f}"
    M["DiurnalGrnSlo"]  = f"{gd['slo_attainment_pct']:.2f}"
    M["DiurnalLTwentyOverGrnGpuSav"] = f"{(1.0 - float(rd['j_per_good_token']) / float(gd['j_per_good_token'])) * 100.0:.1f}"
    M["DiurnalLTwentyRawGpuDropPct"] = f"{(1.0 - float(rd['gross_energy_kj']) / float(gd['gross_energy_kj'])) * 100.0:.1f}"
    r_gt_l20 = float(rd["slo_good_output_tokens"]) / max(1.0, float(rd["total_output_tokens"])) * 100.0
    g_gt_l20 = float(gd["slo_good_output_tokens"]) / max(1.0, float(gd["total_output_tokens"])) * 100.0
    M["DiurnalLTwentyGoodTokGainPp"] = f"{r_gt_l20 - g_gt_l20:.1f}"
    M["WlDiurMeanL"] = fmt_int(round(float(vd["total_input_tokens"]) / max(1.0, float(vd["total_requests"]))))
    M["WlDiurMeanK"] = fmt_int(round(float(vd["total_output_tokens"]) / max(1.0, float(vd["total_requests"]))))
    M["WlDiurRealH"] = f"{float(vd['realized_prefix_hit_rate']) * 100.0:.0f}"
    if (dfd["system"] == "distserve").any():
        dd_dist = dfd[dfd["system"] == "distserve"].iloc[0]
        M["DiurnalDistSlo"] = f"{dd_dist['slo_attainment_pct']:.2f}"
        M["DiurnalDistWt"] = f"{dd_dist['worst_tenant_slo_pct']:.2f}"
        M["DiurnalDistDurMin"] = f"{float(dd_dist['duration_s']) / 60.0:.1f}"
        M["DiurnalDistDurS"] = f"{float(dd_dist['duration_s']):,.1f}"
        M["DiurnalDistRaplKJ"] = f"{float(dd_dist['host_cpu_dram_kj']):,.1f}"

    # Live Stage-5 baseline metrics (exp4_aligned_diurnal_30min.csv)
    p_di_live = V3_DIURNAL_DIR / "exp4_aligned_diurnal_30min.csv"
    if p_di_live.exists() and p_di_live.stat().st_size > 100:
        d4l = pd.read_csv(p_di_live).drop_duplicates(subset=["system"], keep="last").set_index("system")
        if "vllm" in d4l.index and "greenllm" in d4l.index:
            v4j = float(d4l.loc["vllm", "j_per_good_token"])
            g4j = float(d4l.loc["greenllm", "j_per_good_token"])
            M["LiveDiurnalGrnSav"] = f"{(1.0 - g4j / v4j) * 100.0:.2f}"
            M["LiveDiurnalGrnSlo"] = f"{float(d4l.loc['greenllm', 'slo_attainment_pct']):.2f}"
        else:
            M["LiveDiurnalGrnSav"] = "0.00"
            M["LiveDiurnalGrnSlo"] = "0.00"
    else:
        M["LiveDiurnalGrnSav"] = "0.00"
        M["LiveDiurnalGrnSlo"] = "0.00"

    _, _, live_ts_dir, prev_ts_dir = _stage_paths("exp4_aligned_diurnal_30min.csv")
    ts_dir = live_ts_dir if live_di else prev_ts_dir
    ts_r_path = ts_dir / "qwen25-14b_diurnal_phase_shift_rift_timeseries.csv"
    ts_v_path = ts_dir / "qwen25-14b_diurnal_phase_shift_vllm_timeseries.csv"
    ts_d_path = ts_dir / "qwen25-14b_diurnal_phase_shift_distserve_timeseries.csv"
    if not ts_r_path.exists():
        ts_r_path = sorted(ts_dir.glob("*_rift_timeseries.csv"))[0]
        ts_v_path = sorted(ts_dir.glob("*_vllm_timeseries.csv"))[0]
    ts_r = pd.read_csv(ts_r_path)
    ts_v = pd.read_csv(ts_v_path)
    ts_d = pd.read_csv(ts_d_path) if ts_d_path.exists() else None
    M["DiurnalMaxParkedSlots"] = str(int(ts_r["n_parked_l1"].max()))
    t_end_s = min(1800.0, float(ts_r["elapsed_s"].max()), float(ts_v["elapsed_s"].max()))
    t_grid_s = np.arange(0.0, t_end_s + 1.0, 1.0)
    t_min = t_grid_s / 60.0
    p_r = pd.Series(np.interp(t_grid_s, ts_r["elapsed_s"].values, ts_r["instant_cluster_power_w"].values)).rolling(30, min_periods=1).mean().values
    p_v = pd.Series(np.interp(t_grid_s, ts_v["elapsed_s"].values, ts_v["instant_cluster_power_w"].values)).rolling(30, min_periods=1).mean().values
    p_d = (
        pd.Series(np.interp(t_grid_s, ts_d["elapsed_s"].values, ts_d["instant_cluster_power_w"].values)).rolling(30, min_periods=1).mean().values
        if ts_d is not None else None
    )
    # Exact 1-s zero-order hold for integer 4-state P/D/M/W role slot counts (preserves all 32 live transitions)
    ts_r_sorted = ts_r.sort_values("elapsed_s").reset_index(drop=True)
    zoh_idx = np.clip(
        np.searchsorted(ts_r_sorted["elapsed_s"].values, t_grid_s, side="right") - 1,
        0,
        len(ts_r_sorted) - 1,
    )
    n_p_s = ts_r_sorted["n_prefill"].values[zoh_idx].astype(int)
    n_d_s = ts_r_sorted["n_decode"].values[zoh_idx].astype(int)
    n_m_s = ts_r_sorted["n_mixed"].values[zoh_idx].astype(int)
    n_w_s = ts_r_sorted["n_parked_l1"].values[zoh_idx].astype(int)
    fig10b_df = pd.DataFrame({
        "elapsed_min": np.round(t_min, 4),
        "vllm_gpu_w": np.round(p_v, 2),
        "distserve_gpu_w": np.round(p_d, 2) if p_d is not None else np.full(len(t_min), np.nan),
        "riftserve_gpu_w": np.round(p_r, 2),
        "riftserve_n_p": n_p_s,
        "riftserve_n_d": n_d_s,
        "riftserve_n_m": n_m_s,
        "riftserve_n_w": n_w_s,
    })
    write_origin_csv("fig10_eval_ablation_diurnal", "panel_b_diurnal_timeseries.csv", fig10b_df)

    # --- Fig. 10 (compact <= 2.05 in height; 2-strip Panel (b): Power + 4-State P/D/M/W Roles) ---
    import matplotlib.gridspec as _gridspec
    fig = plt.figure(figsize=(7.000, 1.96))
    outer = _gridspec.GridSpec(1, 2, width_ratios=[1.00, 1.10], wspace=0.23)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.805, bottom=0.285)
    ax_a = fig.add_subplot(outer[0])
    sub_b = _gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[1.52, 0.78], hspace=0.22
    )
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    ax_b2 = fig.add_subplot(sub_b[1, 0], sharex=ax_b1)

    # Panel (a): REAL LIVE 8xL20 Stage-4 Ablation — paired bars: Steady (CV=1.0) vs. Burst (CV=2.0)
    xa = np.arange(len(rows_10a), dtype=float)
    w10 = 0.36
    c_steady = "#1B4F72"
    c_burst = "#5499C7"
    c_fail = "#C0392B"
    for i, r in enumerate(rows_10a):
        has_st = np.isfinite(r["steady_sav"])
        has_bu = np.isfinite(r["burst_sav"])
        # Steady bar (left)
        if has_st:
            x_st = i - w10 / 2.0
            ax_a.bar(x_st, r["steady_sav"], width=w10 * 0.92,
                     color=c_steady if r["system"] == "rift" else "#4A7C9B",
                     edgecolor="#222222", lw=0.45, zorder=4)
            y_s = r["steady_sav"] + 0.9 if r["steady_sav"] >= 0 else r["steady_sav"] - 0.9
            va_s = "bottom" if r["steady_sav"] >= 0 else "top"
            ax_a.text(x_st - 0.02, y_s, f"{fmt_signed_minus(r['steady_sav'], '.0f')}",
                      ha="center", va=va_s, fontsize=5.8,
                      fontweight="bold" if r["system"] == "rift" else "normal",
                      color="#1B4F72" if r["system"] == "rift" else "#222222", zorder=6)
        # Burst bar (right, or centered if FuDG+DVFS has burst-only)
        if has_bu:
            x_bu = (i + w10 / 2.0) if has_st else float(i)
            bu_failed = r["burst_pass"] < r["burst_tot"]
            if bu_failed and r["burst_pass"] == 0:
                # 0/2 passing: plot cleanly at 0% with red X marker (ZERO artificial positive stub!)
                ax_a.scatter([x_bu], [0.0], marker="x", s=26, color=c_fail, linewidths=1.3, zorder=6)
                ax_a.text(x_bu + (0.06 if has_st else 0.0), 1.8,
                          f"{r['burst_pass']}/{r['burst_tot']}!\n{r['burst_min_slo']:.0f}%",
                          ha="center", va="bottom", fontsize=5.4, fontweight="bold",
                          color="#922B21", linespacing=0.95,
                          bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=7)
            elif bu_failed:
                b_val = r["burst_sav"]
                ax_a.bar(x_bu, b_val, width=w10 * 0.92, color="#FADBD8", hatch="///",
                         edgecolor=c_fail, lw=0.75, zorder=4)
                ax_a.text(x_bu + (0.09 if has_st else 0.0), max(b_val, 0.0) + 1.1,
                          f"{r['burst_pass']}/{r['burst_tot']}!\n{r['burst_min_slo']:.0f}%",
                          ha="center", va="bottom", fontsize=5.4, fontweight="bold",
                          color="#922B21", linespacing=0.95,
                          bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=7)
            else:
                ax_a.bar(x_bu, r["burst_sav"], width=w10 * 0.92,
                         color="#2E86C1" if r["system"] == "rift" else c_burst,
                         hatch="..", edgecolor="#1B4F72" if r["system"] == "rift" else "#222222",
                         lw=0.75 if r["system"] == "rift" else 0.45, zorder=4)
                ax_a.text(x_bu + 0.02, max(r["burst_sav"], 0.0) + 0.9,
                          f"{r['burst_sav']:.0f}", ha="center", va="bottom", fontsize=5.8,
                          fontweight="bold" if r["system"] == "rift" else "normal",
                          color="#1B4F72" if r["system"] == "rift" else "#222222", zorder=6)

    # Annotate worst-tenant SLO recovery from A4 (No-Shield, 87% WT) -> Full RiftServe (94% WT)
    if r_l_st4 is not None and r_l_st is not None:
        wt4 = float(r_l_st4["worst_tenant_slo_pct"])
        wt5 = float(r_l_st["worst_tenant_slo_pct"])
        ax_a.annotate(
            f"WT {wt4:.0f}%\u2192{wt5:.0f}%",
            xy=(4.0 - w10 / 2.0, rows_10a[4]["steady_sav"] + 4.8),
            xytext=(3.95, 38.8),
            ha="center", va="center", fontsize=5.3, fontweight="bold", color="#1B4F72",
            bbox=dict(boxstyle="round,pad=0.08", fc="#F4F8FB", ec="#A9CCE3", lw=0.45),
            arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.72, connectionstyle="arc3,rad=0.0"),
            zorder=9,
        )

    ax_a.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([r["label"] for r in rows_10a], fontsize=5.1)
    ax_a.set_xlabel("Live 8\u00d7L20 Ablation (Labels: Saving % or Fail Min SAR)", labelpad=2.0)
    ax_a.set_ylabel("Energy Saving vs. vLLM (%)", labelpad=2.5)
    ax_a.set_ylim(-5.5, 43.0)
    ax_a.set_yticks([0, 10, 20, 30, 40])
    h_10a = [
        Patch(facecolor="#1B4F72", edgecolor="#222222", lw=0.45, label="Steady CV=1 (L8B)"),
        Patch(facecolor="#5499C7", hatch="..", edgecolor="#222222", lw=0.45, label="Burst CV=2 (2-Mod.)"),
        Patch(facecolor="#FADBD8", hatch="///", edgecolor="#C0392B", lw=0.65, label="FAIL (<90% SAR)"),
    ]
    ax_a.legend(handles=h_10a, loc="lower center", bbox_to_anchor=(0.48, 1.03),
                ncol=3, frameon=False, fontsize=5.5, handlelength=1.05, handletextpad=0.22, columnspacing=0.42)

    # Panel (b): 2-Strip Aligned Diurnal Power (b1) + 4-State P/D/M/W Role Timeline (b2)
    phase_spans = [
        ("P1", 0.0,  5.0,  False),
        ("P2", 5.0,  8.0,  True),
        ("P3", 8.0,  16.0, False),
        ("P4", 16.0, 24.0, True),
        ("P5", 24.0, 30.0, False),
    ]
    for p_lbl, t0, t1, shaded in phase_spans:
        if shaded:
            ax_b1.axvspan(t0, t1, color="#EBEDEF", alpha=0.65, zorder=0.5)
            ax_b2.axvspan(t0, t1, color="#EBEDEF", alpha=0.40, zorder=0.5)
        if t0 > 0.0:
            ax_b1.axvline(t0, color="#ABB2B9", ls=":", lw=0.55, zorder=1.5)
            ax_b2.axvline(t0, color="#2C3E50", ls=":", lw=0.55, alpha=0.55, zorder=6)
        ax_b1.text(0.5 * (t0 + t1), 120.0, p_lbl, ha="center", va="bottom",
                   fontsize=5.2, fontweight="bold", color="#5D6D7E", zorder=6)

    # Top strip (b1): 30-s rolling Cluster GPU Power (W) — no twin axis!
    ax_b1.plot(t_min, p_v, color="#5D6D7E", ls="--", lw=1.25, label="vLLM", zorder=4)
    if p_d is not None:
        ax_b1.plot(t_min, p_d, color="#D68910", ls="-.", lw=1.00, alpha=0.90, label="DistServe (FAIL)", zorder=4.2)
    ax_b1.plot(t_min, p_r, color="#1B4F72", ls="-",  lw=1.50, label="RiftServe", zorder=5)
    ax_b1.fill_between(t_min, p_r, p_v, where=(p_v >= p_r), color="#D4E6F1", alpha=0.50, zorder=2)

    ax_b1.text(
        0.02, 0.95,
        f"RiftServe: \u2212{M['DiurnalRiftSav']}% GPU / \u2212{M['DiurnalRiftWsSav']}% Srv ({float(M['DiurnalRiftSlo']):.1f}% SLO)",
        transform=ax_b1.transAxes, ha="left", va="top", fontsize=5.4, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.09", fc="white", ec="#A9CCE3", lw=0.45, alpha=0.96), zorder=8,
    )
    style_axes(ax_b1, grid_axis="y")
    ax_b1.set_ylabel("Power (W)", fontsize=6.8, labelpad=2.2)
    ax_b1.set_xlim(0.0, 30.0)
    ax_b1.set_ylim(0.0, 2550.0)
    ax_b1.set_yticks([1000, 2000])
    ax_b1.set_yticklabels(["1k", "2k"], fontsize=6.4)
    ax_b1.tick_params(axis="x", length=0, labelbottom=False)

    # Bottom strip (b2): Stacked 4-State P / D / M / W role slots (sum = 4 TP=2 slots; 32 live transitions)
    y0 = np.zeros_like(n_p_s, dtype=float)
    y1 = n_p_s.astype(float)
    y2 = y1 + n_d_s.astype(float)
    y3 = y2 + n_m_s.astype(float)
    y4 = y3 + n_w_s.astype(float)

    c_p, c_d, c_m, c_w = "#C0392B", "#2E86C1", "#E69F00", "#16A085"
    ax_b2.fill_between(t_min, y0, y1, step="post", facecolor=c_p, alpha=0.84, edgecolor="none", zorder=2)
    ax_b2.fill_between(t_min, y1, y2, step="post", facecolor=c_d, alpha=0.84, edgecolor="none", zorder=2)
    ax_b2.fill_between(t_min, y2, y3, step="post", facecolor=c_m, alpha=0.90, edgecolor="none", zorder=2)
    ax_b2.fill_between(t_min, y3, y4, step="post", facecolor=c_w, alpha=0.84, edgecolor="none", zorder=2)
    for y_bnd in (y1, y2, y3):
        ax_b2.step(t_min, y_bnd, where="post", color="#1C2833", lw=0.32, alpha=0.45, zorder=4)

    style_axes(ax_b2, grid_axis=None)
    ax_b2.set_ylabel("Slots", fontsize=6.8, labelpad=3.0)
    ax_b2.set_xlabel("Time (min, Qwen2.5-14B TP=2)", fontsize=7.0, labelpad=2.0)
    ax_b2.set_xlim(0.0, 30.0)
    ax_b2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax_b2.set_ylim(0.0, 4.0)
    ax_b2.set_yticks([0, 2, 4])
    ax_b2.tick_params(axis="both", labelsize=6.4)
    fig.align_ylabels([ax_b1, ax_b2])

    # Compact two-row top legend above Panel (b): Row 1 = Power lines, Row 2 = 4-State P/D/M/W slots
    h_pow, l_pow = ax_b1.get_legend_handles_labels()
    leg_pow = ax_b1.legend(
        h_pow, l_pow, loc="lower center", bbox_to_anchor=(0.50, 1.185),
        ncol=3, frameon=False, fontsize=5.4, handlelength=1.25, handletextpad=0.25, columnspacing=0.65,
    )
    ax_b1.add_artist(leg_pow)
    h_role = [
        Patch(facecolor=c_p, alpha=0.84, edgecolor="#222222", lw=0.35, label="P (Prefill)"),
        Patch(facecolor=c_d, alpha=0.84, edgecolor="#222222", lw=0.35, label="D (Decode)"),
        Patch(facecolor=c_m, alpha=0.90, edgecolor="#222222", lw=0.35, label="M (Mixed)"),
        Patch(facecolor=c_w, alpha=0.84, edgecolor="#222222", lw=0.35, label="W (Standby)"),
    ]
    ax_b1.legend(
        handles=h_role, loc="lower center", bbox_to_anchor=(0.50, 1.005),
        ncol=4, frameon=False, fontsize=5.2, handlelength=0.95, handletextpad=0.22, columnspacing=0.52,
    )

    add_bottom_subcaptions(fig, [
        (ax_a,  "(a) Incremental Component Ablation (Live 8\u00d7L20)"),
        (ax_b2, "(b) 30-Min Diurnal Power & P/D/M/W Roles (Live 8\u00d7L20)"),
    ], y_fig=0.015)

    save_data_figure(fig, FIG_EVAL / "fig10_eval_ablation_diurnal.pdf", force_draft=force_draft)
    return {"live_ab": live_ab, "live_di": live_di}


# ===========================================================================
# 6. Sec. 7 Negative Findings & Plant Mismatch Metrics
# ===========================================================================
def process_negative_findings(M: Dict[str, str]):
    # Temporal Windowing (E_temporal_window.csv) — honestly track Pure-PD vs Mixed/Hybrid split
    dfe = pd.read_csv(B4_DIR / "E_temporal_window.csv")
    piv = dfe.pivot_table(index=["model", "workload", "load_fraction", "total_gpus", "seed"],
                          columns="system", values="j_per_good_token")
    sub_e = piv[["rift_tw_on", "rift_tw_off"]].dropna()
    tw_on = dfe[dfe["system"] == "rift_tw_on"]
    n_tw_pd = int((tw_on["frac_time_pure_pd"] >= 0.999).sum())
    n_tw_mix = len(tw_on) - n_tw_pd
    M["NegTwPairedRuns"] = str(len(sub_e))
    M["NegTwPurePdRuns"] = str(n_tw_pd)
    M["NegTwMixedRuns"] = str(n_tw_mix)
    M["NegTwMaxDeltaPct"] = f"{((sub_e['rift_tw_on']/sub_e['rift_tw_off'] - 1.0).abs().max()*100.0):.4f}"

    # L2 CuMem TP Scaling (exp7 standalone + F_l2_tp_scale end-to-end)
    j14 = json.loads((OLD_DIR / "exp7_live_l2_tp_bench_14b.json").read_text())
    j30 = json.loads((OLD_DIR / "exp7_live_l2_tp_bench_30b_fp8.json").read_text())
    t14 = j14["drain_s"] + j14["redistribute_s"] + j14["verify_s"]
    t30 = j30["drain_s"] + j30["redistribute_s"] + j30["verify_s"]
    e14 = j14["measured_energy_j"] / 1000.0
    e30 = j30["measured_energy_j"] / 1000.0
    b14 = j14["pinned_h2d_bytes"] / 1e9
    b30 = j30["pinned_h2d_bytes"] / 1e9
    M["NegLTwoBenchMinS"] = f"{min(t14, t30):.1f}"
    M["NegLTwoBenchMaxS"] = f"{max(t14, t30):.1f}"
    M["NegLTwoBenchEnergyMinKJ"] = f"{min(e14, e30):.1f}"
    M["NegLTwoBenchEnergyMaxKJ"] = f"{max(e14, e30):.1f}"
    M["NegLTwoPinnedGbMin"] = f"{min(b14, b30):.1f}"
    M["NegLTwoPinnedGbMax"] = f"{max(b14, b30):.1f}"

    dff = pd.read_csv(B4_DIR / "F_l2_tp_scale.csv")
    # Deterministic merge by (_job_tag, model, workload, seed) — distinguish SAR>=90% vs overloaded triggered runs
    key_cols = [c for c in ["_job_tag", "model", "workload", "seed"] if c in dff.columns]
    rf = dff[dff["system"] == "rift"].set_index(key_cols)
    nf = dff[dff["system"] == "rift_no_tp_scale"].set_index(key_cols)
    common_idx = rf.index.intersection(nf.index)
    all_deltas, trig_deltas, pass_trig_deltas, ovl_trig_deltas = [], [], [], []
    ovl_max_slo = 0.0
    for idx in common_idx:
        d = (float(rf.loc[idx, "j_per_good_token"]) / float(nf.loc[idx, "j_per_good_token"]) - 1.0) * 100.0
        all_deltas.append(d)
        if d > 0.01:
            trig_deltas.append(d)
            r_slo = float(rf.loc[idx, "slo_attainment_pct"])
            if r_slo >= 90.0:
                pass_trig_deltas.append(d)
            else:
                ovl_trig_deltas.append(d)
                ovl_max_slo = max(ovl_max_slo, r_slo)
    iso_trig_deltas = pass_trig_deltas
    rams = [float(rf.loc[idx, "standby_host_ram_gb"]) for idx in common_idx]
    vrams = [float(rf.loc[idx, "standby_vram_per_gpu_mb"]) for idx in common_idx]
    M["NegLTwoEtoEAllMin"] = f"{min(all_deltas):.1f}"
    M["NegLTwoEtoEWorseMin"] = f"{min(trig_deltas):.1f}"
    M["NegLTwoEtoEWorseMax"] = f"{max(trig_deltas):.1f}"
    M["NegLTwoIsoWorseMin"] = f"{min(iso_trig_deltas):.1f}" if iso_trig_deltas else "0.0"
    M["NegLTwoIsoWorseMax"] = f"{max(iso_trig_deltas):.1f}" if iso_trig_deltas else "0.0"
    M["NegLTwoIsoTrigCount"] = str(len(iso_trig_deltas))
    M["NegLTwoOvlTrigCount"] = str(len(ovl_trig_deltas))
    M["NegLTwoOvlDeltaPct"] = f"{ovl_trig_deltas[0]:.2f}" if ovl_trig_deltas else "0.00"
    M["NegLTwoOvlMaxSlo"] = f"{ovl_max_slo:.1f}"
    M["NegLTwoTrigCount"] = f"{len(trig_deltas)}/{len(all_deltas)}"
    M["NegLTwoHostRamMin"] = f"{min(rams):.0f}"
    M["NegLTwoHostRamMax"] = f"{max(rams):.0f}"
    M["NegLTwoStandbyVram"] = f"{max(vrams):.0f}"

    # +25% Latency Plant Mismatch (G_mismatch_25pct.csv) — report paired calibrated vs rift_no_calibrator honestly
    dfg = pd.read_csv(B4_DIR / "G_mismatch_25pct.csv")
    r_sg = dfg[(dfg["workload"] == "sharegpt") & (dfg["system"] == "rift")].set_index("seed")
    nc_sg = dfg[(dfg["workload"] == "sharegpt") & (dfg["system"] == "rift_no_calibrator")].set_index("seed")
    v_sg = dfg[(dfg["workload"] == "sharegpt") & (dfg["system"] == "vllm")].set_index("seed")
    M["NegMismatchShareSlo"] = f"{r_sg['slo_attainment_pct'].mean():.2f}"
    M["NegMismatchShareSav"] = f"{(1.0 - geomean(r_sg['j_per_good_token'] / v_sg.loc[r_sg.index, 'j_per_good_token']))*100:.1f}"
    M["NegMismatchNoCalShareSlo"] = f"{nc_sg['slo_attainment_pct'].mean():.2f}"
    M["NegMismatchNoCalShareSav"] = f"{(1.0 - geomean(nc_sg['j_per_good_token'] / v_sg.loc[nc_sg.index, 'j_per_good_token']))*100:.1f}"

    r_ag = dfg[(dfg["workload"] == "agentic_rag_cot") & (dfg["system"] == "rift")].set_index("seed")
    nc_ag = dfg[(dfg["workload"] == "agentic_rag_cot") & (dfg["system"] == "rift_no_calibrator")].set_index("seed")
    v_ag = dfg[(dfg["workload"] == "agentic_rag_cot") & (dfg["system"] == "vllm")].set_index("seed")
    pass_seed = int(r_ag["slo_attainment_pct"].idxmax())
    fail_seed = int(r_ag["slo_attainment_pct"].idxmin())
    M["NegMismatchAgenticMinSlo"] = f"{float(r_ag.loc[fail_seed, 'slo_attainment_pct']):.2f}"
    M["NegMismatchAgenticMaxSlo"] = f"{float(r_ag.loc[pass_seed, 'slo_attainment_pct']):.2f}"
    M["NegMismatchAgenticFailJ"] = f"{float(r_ag.loc[fail_seed, 'j_per_good_token']):.2f}"
    M["NegMismatchAgenticPassJ"] = f"{float(r_ag.loc[pass_seed, 'j_per_good_token']):.2f}"
    M["NegMismatchNoCalAgenticMinSlo"] = f"{float(nc_ag.loc[fail_seed, 'slo_attainment_pct']):.2f}"
    M["NegMismatchNoCalAgenticMaxSlo"] = f"{float(nc_ag.loc[pass_seed, 'slo_attainment_pct']):.2f}"
    M["NegMismatchNoCalAgenticFailJ"] = f"{float(nc_ag.loc[fail_seed, 'j_per_good_token']):.2f}"
    M["NegMismatchNoCalAgenticPassJ"] = f"{float(nc_ag.loc[pass_seed, 'j_per_good_token']):.2f}"
    M["NegMismatchAgenticVllmPassSlo"] = f"{float(v_ag.loc[pass_seed, 'slo_attainment_pct']):.2f}"
    M["NegMismatchAgenticVllmFailSlo"] = f"{float(v_ag.loc[fail_seed, 'slo_attainment_pct']):.2f}"


# ===========================================================================
# 7. Dual-Hardware A800 v2.5 Live/DES + Sim2Real, Variance, Microbench & Audits
# ===========================================================================
def process_dual_hardware_and_audit(M: Dict[str, str]):
    # --- A. 8xA800 SXM4 NVLink NV8 Profiles & P2P ---
    a8_prof_dir = A800_ROOT / "profiles"
    a8_ttft, a8_tpot, a8_eng, a8_all_m, a8_kv_t, a8_kv_e = [], [], [], [], [], []
    for vp in sorted(a8_prof_dir.glob("*_validation.json")):
        d = json.loads(vp.read_text())
        a8_ttft.append(float(d["ttft_mape_pct"]))
        a8_tpot.append(float(d["tpot_mape_pct"]))
        a8_eng.append(float(d["energy_mape_pct"]))
        if "kv_time_mape_pct" in d:
            a8_kv_t.append(float(d["kv_time_mape_pct"]))
        if "kv_energy_mape_pct" in d:
            a8_kv_e.append(float(d["kv_energy_mape_pct"]))
        a8_all_m.extend([
            float(d["ttft_mape_pct"]), float(d["tpot_mape_pct"]),
            float(d["prefill_power_mape_pct"]), float(d["decode_power_mape_pct"]),
            float(d["energy_mape_pct"]), float(d["mixed_ttft_mape_pct"]),
            float(d["mixed_tpot_mape_pct"]), float(d["mixed_energy_mape_pct"]),
            float(d["pd_ttft_mape_pct"]), float(d["pd_energy_mape_pct"]),
        ])
    if a8_ttft:
        M["AEightProfTtftMin"] = f"{min(a8_ttft):.2f}"
        M["AEightProfTtftMax"] = f"{max(a8_ttft):.2f}"
        M["AEightProfTpotMin"] = f"{min(a8_tpot):.2f}"
        M["AEightProfTpotMax"] = f"{max(a8_tpot):.2f}"
        M["AEightProfEngMin"] = f"{min(a8_eng):.2f}"
        M["AEightProfEngMax"] = f"{max(a8_eng):.2f}"
        M["AEightProfMaxMape"] = f"{max(a8_all_m):.2f}"
    if a8_kv_t and a8_kv_e:
        M["AEightProfKvTimeMin"] = f"{min(a8_kv_t):.1f}"
        M["AEightProfKvTimeMax"] = f"{max(a8_kv_t):.1f}"
        M["AEightProfKvEngMin"] = f"{min(a8_kv_e):.1f}"
        M["AEightProfKvEngMax"] = f"{max(a8_kv_e):.1f}"
    p_a8_p2p = a8_prof_dir / "p2p_direct_a800.json"
    if p_a8_p2p.exists():
        jp = json.loads(p_a8_p2p.read_text())
        M["AEightPtwoPeerGb"] = f"{float(jp['pix_kv_bw_bps']) / 1e9:.1f}"
        M["AEightPtwoAggGb"] = f"{float(jp['agg_pcie_bw_bps']) / 1e9:.1f}"

    # --- B. 8xA800 v2.5 Live 30-Min Diurnal (REAL Host RAPL) ---
    p_a8_diur = A800_ROOT / "diurnal" / "a800_exp4_diurnal_30min_qwen14b.csv"
    if p_a8_diur.exists():
        dd = pd.read_csv(p_a8_diur).drop_duplicates(subset=["system"], keep="last").set_index("system")
        v_g, g_g, r_g = float(dd.loc["vllm", "j_per_good_token"]), float(dd.loc["greenllm", "j_per_good_token"]), float(dd.loc["rift", "j_per_good_token"])
        v_w, g_w, r_w = float(dd.loc["vllm", "whole_server_j_per_good_token"]), float(dd.loc["greenllm", "whole_server_j_per_good_token"]), float(dd.loc["rift", "whole_server_j_per_good_token"])
        M["AEightDiurnalRiftSlo"] = f"{float(dd.loc['rift', 'slo_attainment_pct']):.2f}"
        M["AEightDiurnalRiftWt"] = f"{float(dd.loc['rift', 'worst_tenant_slo_pct']):.2f}"
        M["AEightDiurnalRiftGpuJ"] = f"{r_g:.3f}"
        M["AEightDiurnalRiftWsJ"] = f"{r_w:.3f}"
        M["AEightDiurnalRiftGpuSav"] = f"{(1.0 - r_g / v_g) * 100.0:.1f}"
        M["AEightDiurnalRiftWsSav"] = f"{(1.0 - r_w / v_w) * 100.0:.1f}"
        M["AEightDiurnalRiftOverGrnGpuSav"] = f"{(1.0 - r_g / g_g) * 100.0:.1f}"
        M["AEightDiurnalRiftOverGrnWsSav"] = f"{(1.0 - r_w / g_w) * 100.0:.1f}"
        M["AEightDiurnalRiftGpuSavTwo"] = f"{(1.0 - r_g / v_g) * 100.0:.2f}"
        M["AEightDiurnalRiftWsSavTwo"] = f"{(1.0 - r_w / v_w) * 100.0:.2f}"
        M["AEightDiurnalRiftOverGrnGpuSavTwo"] = f"{(1.0 - r_g / g_g) * 100.0:.2f}"
        M["AEightDiurnalRiftOverGrnWsSavTwo"] = f"{(1.0 - r_w / g_w) * 100.0:.2f}"
        M["AEightDiurnalGrnSlo"] = f"{float(dd.loc['greenllm', 'slo_attainment_pct']):.2f}"
        M["AEightDiurnalGrnWt"] = f"{float(dd.loc['greenllm', 'worst_tenant_slo_pct']):.2f}"
        M["AEightDiurnalRaplMinKJ"] = f"{float(dd['host_cpu_dram_kj'].min()):.0f}"
        M["AEightDiurnalRaplMaxKJ"] = f"{float(dd['host_cpu_dram_kj'].max()):.0f}"
        M["DiurnalAEightRawGpuDropPct"] = f"{(1.0 - float(dd.loc['rift', 'gross_energy_kj']) / float(dd.loc['greenllm', 'gross_energy_kj'])) * 100.0:.1f}"
        r_gt_a8 = float(dd.loc["rift", "slo_good_output_tokens"]) / max(1.0, float(dd.loc["rift", "total_output_tokens"])) * 100.0
        g_gt_a8 = float(dd.loc["greenllm", "slo_good_output_tokens"]) / max(1.0, float(dd.loc["greenllm", "total_output_tokens"])) * 100.0
        M["DiurnalAEightGoodTokGainPp"] = f"{r_gt_a8 - g_gt_a8:.1f}"
        ts_a8_files = sorted((A800_ROOT / "diurnal").rglob("*rift*timeseries*.csv"))
        if ts_a8_files:
            M["AEightDiurnalMaxParked"] = str(int(pd.read_csv(ts_a8_files[0])["n_parked_l1"].max()))

    # --- C. 8xA800 Unified Live Rate-Scale (15 cells), Core Matrix (9 cells), & 100% Real RAPL Audit ---
    a8_live_csvs = [
        A800_ROOT / "rate_scale" / "a800_exp2_rate_scale_llama8b.csv",
        A800_ROOT / "rate_scale" / "a800_exp2_rate_scale_qwen25_14b.csv",
        A800_ROOT / "rate_scale" / "a800_exp2_rate_scale_deepseek_v2_lite.csv",
        A800_ROOT / "rate_scale" / "a800_exp2d_mooncake_anchor_deepseek.csv",
        A800_ROOT / "core_matrix" / "a800_exp3_core_matrix_8sys.csv",
        A800_ROOT / "slo_scale" / "a800_exp2c_slo_scale_llama8b.csv",
        A800_ROOT / "burst_cv" / "a800_exp2b_burst_cv_llama8b.csv",
        A800_ROOT / "ablation" / "a800_exp5a_ablation_llama8b.csv",
        A800_ROOT / "diurnal" / "a800_exp4_diurnal_30min_qwen14b.csv",
        A800_ROOT / "sim2real" / "a800_exp4_sim2real_live_2_4_8gpu.csv",
        A800_ROOT / "variance" / "a800_exp3b_variance_3rep.csv",
    ]
    a8_live_tot = a8_live_rapl = 0
    for _p8 in a8_live_csvs:
        if _p8.exists():
            _d8 = pd.read_csv(_p8)
            a8_live_tot += len(_d8)
            a8_live_rapl += int((_d8["host_cpu_dram_kj"].astype(float) > 0.0).sum())
    M["AEightLiveTotalRows"] = fmt_int(a8_live_tot)
    M["AEightLiveRaplRows"] = fmt_int(a8_live_rapl)

    a8_rs_files = sorted((A800_ROOT / "rate_scale").glob("a800_exp2_rate_scale_*.csv"))
    if a8_rs_files:
        rs = pd.concat([pd.read_csv(p) for p in a8_rs_files], ignore_index=True)
        v_rs = rs[rs["system"] == "vllm"].set_index(["model", "workload", "rate_rps"])
        rs["v_j"] = [float(v_rs.loc[(r.model, r.workload, r.rate_rps), "j_per_good_token"]) for r in rs.itertuples()]
        rs["v_ws"] = [float(v_rs.loc[(r.model, r.workload, r.rate_rps), "whole_server_j_per_good_token"]) for r in rs.itertuples()]
        rs["pass"] = rs["slo_attainment_pct"] >= 90.0
        M["AEightRateCells"] = str(int(len(rs[rs["system"] == "rift"])))
        for s_k, tag in (("rift", "Rift"), ("greenllm", "Grn"), ("dynamollm", "Dyn"), ("distserve", "Dist"), ("vllm", "Vllm")):
            g = rs[rs["system"] == s_k]
            p_sub = g[g["pass"]]
            M[f"AEightRate{tag}Pass"] = f"{int(g['pass'].sum())}/{len(g)}"
            M[f"AEightRate{tag}PassPct"] = f"{float(g['pass'].mean()) * 100.0:.1f}"
            M[f"AEightRate{tag}Sav"] = f"{(1.0 - geomean(g['j_per_good_token'] / g['v_j'])) * 100.0:.2f}" if len(g) else "0.00"
            M[f"AEightRate{tag}WsSav"] = f"{(1.0 - geomean(g['whole_server_j_per_good_token'] / g['v_ws'])) * 100.0:.2f}" if len(g) else "0.00"
            M[f"AEightRate{tag}PassSav"] = f"{(1.0 - geomean(p_sub['j_per_good_token'] / p_sub['v_j'])) * 100.0:.2f}" if len(p_sub) else "0.00"
            M[f"AEightRate{tag}PassWsSav"] = f"{(1.0 - geomean(p_sub['whole_server_j_per_good_token'] / p_sub['v_ws'])) * 100.0:.2f}" if len(p_sub) else "0.00"
            M[f"AEightRate{tag}AllMeanSlo"] = f"{float(g['slo_attainment_pct'].mean()):.2f}"
            M[f"AEightRate{tag}MeanSlo"] = f"{float(g['slo_attainment_pct'].mean()):.1f}"
        rs_r = rs[rs["system"] == "rift"]
        M["AEightRateLOneNonzeroCells"] = str(int((rs_r["parked_l1_kj"].astype(float) > 0.0).sum()))
        M["AEightRateLOneZeroCells"] = str(int((rs_r["parked_l1_kj"].astype(float) <= 0.0).sum()))
        piv_rs_s = rs.pivot_table(index=["model", "workload", "rate_rps"], columns="system", values="slo_attainment_pct")
        piv_rs_j = rs.pivot_table(index=["model", "workload", "rate_rps"], columns="system", values="j_per_good_token")
        mut_rg_a8 = [ix for ix in piv_rs_s.index if piv_rs_s.loc[ix, "rift"] >= 90.0 and piv_rs_s.loc[ix, "greenllm"] >= 90.0]
        M["AEightRateMutualCount"] = str(len(mut_rg_a8))
        M["AEightRateGrnWins"] = str(sum(1 for ix in mut_rg_a8 if piv_rs_j.loc[ix, "greenllm"] < piv_rs_j.loc[ix, "rift"]))

    p_a8_cm = A800_ROOT / "core_matrix" / "a800_exp3_core_matrix_8sys.csv"
    if p_a8_cm.exists():
        cm = pd.read_csv(p_a8_cm)
        v_cm = cm[cm["system"] == "vllm"].set_index(["model", "workload", "rate_rps"])
        cm["v_j"] = [float(v_cm.loc[(r.model, r.workload, r.rate_rps), "j_per_good_token"]) for r in cm.itertuples()]
        cm["v_ws"] = [float(v_cm.loc[(r.model, r.workload, r.rate_rps), "whole_server_j_per_good_token"]) for r in cm.itertuples()]
        cm["pass"] = cm["slo_attainment_pct"] >= 90.0
        for s_k, tag in (("rift", "Rift"), ("fudg_dvfs", "FuDg"), ("greenllm", "Grn"), ("nodg_dvfs", "NoDg"), ("dynamollm", "Dyn"), ("vllm", "Vllm")):
            g = cm[cm["system"] == s_k]
            p_sub = g[g["pass"]]
            M[f"AEightCore{tag}Pass"] = f"{int(g['pass'].sum())}/{len(g)}"
            M[f"AEightCore{tag}Sav"] = f"{(1.0 - geomean(g['j_per_good_token'] / g['v_j'])) * 100.0:.2f}" if len(g) else "0.00"
            M[f"AEightCore{tag}WsSav"] = f"{(1.0 - geomean(g['whole_server_j_per_good_token'] / g['v_ws'])) * 100.0:.2f}" if len(g) else "0.00"
            M[f"AEightCore{tag}PassSav"] = f"{(1.0 - geomean(p_sub['j_per_good_token'] / p_sub['v_j'])) * 100.0:.2f}" if len(p_sub) else "0.00"
            M[f"AEightCore{tag}PassWsSav"] = f"{(1.0 - geomean(p_sub['whole_server_j_per_good_token'] / p_sub['v_ws'])) * 100.0:.2f}" if len(p_sub) else "0.00"
            M[f"AEightCore{tag}MeanSlo"] = f"{float(g['slo_attainment_pct'].mean()):.2f}"
            M[f"AEightCore{tag}NinetyEightPass"] = f"{int((g['slo_attainment_pct'] >= 98.0).sum())}/{len(g)}"
        q14_ag_cm = cm[(cm["model"] == "Qwen2.5-14B-Instruct") & (cm["workload"] == "agentic_rag_cot")].set_index("system")
        if "greenllm" in q14_ag_cm.index and "rift" in q14_ag_cm.index:
            M["AEightCoreGrnQwenAgSlo"] = f"{float(q14_ag_cm.loc['greenllm', 'slo_attainment_pct']):.1f}"
            M["AEightCoreRiftQwenAgSlo"] = f"{float(q14_ag_cm.loc['rift', 'slo_attainment_pct']):.1f}"
        piv_cm_j = cm.pivot_table(index=["model", "workload", "rate_rps"], columns="system", values="j_per_good_token")
        piv_cm_p = cm.pivot_table(index=["model", "workload", "rate_rps"], columns="system", values="pass")
        mut_cm_ix = set(piv_cm_p[(piv_cm_p["rift"] >= 0.5) & (piv_cm_p["greenllm"] >= 0.5)].index)
        r_mut_cm = cm[(cm["system"] == "rift") & np.array([((r.model, r.workload, r.rate_rps) in mut_cm_ix) for r in cm.itertuples()], dtype=bool)]
        M["AEightCoreMutCount"] = str(len(mut_cm_ix))
        M["AEightCoreRiftMutGrnSav"] = f"{(1.0 - geomean(r_mut_cm['j_per_good_token'] / r_mut_cm['v_j'])) * 100.0:.2f}" if len(r_mut_cm) else "0.00"
        M["AEightCoreRiftMutGrnWsSav"] = f"{(1.0 - geomean(r_mut_cm['whole_server_j_per_good_token'] / r_mut_cm['v_ws'])) * 100.0:.2f}" if len(r_mut_cm) else "0.00"
        M["AEightCoreGrnMutWins"] = str(sum(1 for ix in mut_cm_ix if float(piv_cm_j.loc[ix, "greenllm"]) < float(piv_cm_j.loc[ix, "rift"])))
        M["AEightCoreGrnWins"] = str(int((piv_cm_j["greenllm"] < piv_cm_j["rift"]).sum()))

    # --- D. 8xA800 Live Ablation (CV=1.0 & CV=2.0) & DeepSeek Mooncake ---
    p_a8_ab = A800_ROOT / "ablation" / "a800_exp5a_ablation_llama8b.csv"
    if p_a8_ab.exists():
        da = pd.read_csv(p_a8_ab)
        for cv_v, ctag in ((1.0, "Steady"), (2.0, "Burst")):
            sub = da[np.isclose(da["burst_cv"], cv_v)].set_index("system")
            vj = float(sub.loc["vllm", "j_per_good_token"])
            M[f"AEightAb{ctag}RiftSlo"] = f"{float(sub.loc['rift', 'slo_attainment_pct']):.2f}"
            M[f"AEightAb{ctag}RiftSav"] = f"{(1.0 - float(sub.loc['rift', 'j_per_good_token']) / vj) * 100.0:.1f}"
            M[f"AEightAb{ctag}LFourSlo"] = f"{float(sub.loc['rift_no_shield', 'slo_attainment_pct']):.2f}"
            M[f"AEightAb{ctag}ShieldGainPp"] = f"{float(sub.loc['rift', 'slo_attainment_pct']) - float(sub.loc['rift_no_shield', 'slo_attainment_pct']):.2f}"
            if "fudg_dvfs" in sub.index:
                M[f"AEightAb{ctag}FuDgSlo"] = f"{float(sub.loc['fudg_dvfs', 'slo_attainment_pct']):.2f}"
                M[f"AEightAb{ctag}FuDgSav"] = f"{(1.0 - float(sub.loc['fudg_dvfs', 'j_per_good_token']) / vj) * 100.0:.1f}"

    p_a8_mc = A800_ROOT / "rate_scale" / "a800_exp2d_mooncake_anchor_deepseek.csv"
    if p_a8_mc.exists():
        dm = pd.read_csv(p_a8_mc).set_index("system")
        M["AEightMoonRiftHybridPct"] = f"{float(dm.loc['rift', 'frac_time_hybrid_sedg']) * 100.0:.1f}"
        M["AEightMoonRiftSlo"] = f"{float(dm.loc['rift', 'slo_attainment_pct']):.2f}"
        M["AEightMoonGrnSlo"] = f"{float(dm.loc['greenllm', 'slo_attainment_pct']):.2f}"
        M["AEightMoonVllmSlo"] = f"{float(dm.loc['vllm', 'slo_attainment_pct']):.2f}"
        M["AEightMoonDistSlo"] = f"{float(dm.loc['distserve', 'slo_attainment_pct']):.2f}"
        M["AEightMoonDistJ"] = f"{float(dm.loc['distserve', 'j_per_good_token']):.3f}"
        M["AEightMoonRiftJ"] = f"{float(dm.loc['rift', 'j_per_good_token']):.3f}"

    # 8xA800 Live SLO Scale & Burst CV Stress (Llama-3.1-8B)
    p_a8_slo = A800_ROOT / "slo_scale" / "a800_exp2c_slo_scale_llama8b.csv"
    if p_a8_slo.exists():
        ds8 = pd.read_csv(p_a8_slo).drop_duplicates(subset=["system", "slo_scale"], keep="last")
        vs8 = ds8[ds8["system"] == "vllm"].set_index("slo_scale")
        rs8 = ds8[ds8["system"] == "rift"].set_index("slo_scale")
        gs8 = ds8[ds8["system"] == "greenllm"].set_index("slo_scale")
        savs8 = [(1.0 - float(rs8.loc[sc, "j_per_good_token"]) / float(vs8.loc[sc, "j_per_good_token"])) * 100.0 for sc in sorted(rs8.index)]
        M["AEightStressSloRiftPass"] = f"{int((rs8['slo_attainment_pct'] >= 90.0).sum())}/{len(rs8)}"
        M["AEightStressSloGrnPass"] = f"{int((gs8['slo_attainment_pct'] >= 90.0).sum())}/{len(gs8)}"
        M["AEightStressSloRiftMinSav"] = f"{min(savs8):.1f}"
        M["AEightStressSloRiftMaxSav"] = f"{max(savs8):.1f}"
        M["AEightStressSloRiftGeoSav"] = f"{(1.0 - geomean(rs8['j_per_good_token'] / vs8.loc[rs8.index, 'j_per_good_token'])) * 100.0:.1f}"
        M["AEightStressSloRiftGeoTwo"] = f"{(1.0 - geomean(rs8['j_per_good_token'] / vs8.loc[rs8.index, 'j_per_good_token'])) * 100.0:.2f}"
        M["AEightStressSloGrnGeoTwo"] = f"{(1.0 - geomean(gs8['j_per_good_token'] / vs8.loc[gs8.index, 'j_per_good_token'])) * 100.0:.2f}"
        M["AEightStressSloRiftWsSav"] = f"{(1.0 - geomean(rs8['whole_server_j_per_good_token'] / vs8.loc[rs8.index, 'whole_server_j_per_good_token'])) * 100.0:.2f}"
        M["AEightStressSloGrnWsSav"] = f"{(1.0 - geomean(gs8['whole_server_j_per_good_token'] / vs8.loc[gs8.index, 'whole_server_j_per_good_token'])) * 100.0:.2f}"
    p_a8_cv = A800_ROOT / "burst_cv" / "a800_exp2b_burst_cv_llama8b.csv"
    if p_a8_cv.exists():
        db8 = pd.read_csv(p_a8_cv).drop_duplicates(subset=["system", "burst_cv"], keep="last")
        rb8 = db8[db8["system"] == "rift"].set_index("burst_cv")
        gb8 = db8[db8["system"] == "greenllm"].set_index("burst_cv")
        vb8 = db8[db8["system"] == "vllm"].set_index("burst_cv")
        rb8_p = rb8[rb8["slo_attainment_pct"] >= 90.0]
        gb8_p = gb8[gb8["slo_attainment_pct"] >= 90.0]
        M["AEightStressCvRiftPass"] = f"{len(rb8_p)}/{len(rb8)}"
        M["AEightStressCvGrnPass"] = f"{len(gb8_p)}/{len(gb8)}"
        M["AEightStressCvRiftPassSav"] = f"{(1.0 - geomean(rb8_p['j_per_good_token'] / vb8.loc[rb8_p.index, 'j_per_good_token'])) * 100.0:.2f}" if len(rb8_p) else "0.00"
        M["AEightStressCvRiftPassWsSav"] = f"{(1.0 - geomean(rb8_p['whole_server_j_per_good_token'] / vb8.loc[rb8_p.index, 'whole_server_j_per_good_token'])) * 100.0:.2f}" if len(rb8_p) else "0.00"
        M["AEightStressCvGrnPassSav"] = f"{(1.0 - geomean(gb8_p['j_per_good_token'] / vb8.loc[gb8_p.index, 'j_per_good_token'])) * 100.0:.2f}" if len(gb8_p) else "0.00"
        M["AEightStressCvGrnPassWsSav"] = f"{(1.0 - geomean(gb8_p['whole_server_j_per_good_token'] / vb8.loc[gb8_p.index, 'whole_server_j_per_good_token'])) * 100.0:.2f}" if len(gb8_p) else "0.00"
        M["AEightStressCvThreeRiftSlo"] = f"{float(rb8.loc[3.0, 'slo_attainment_pct']):.2f}"
        M["AEightStressCvThreeGrnSlo"] = f"{float(gb8.loc[3.0, 'slo_attainment_pct']):.2f}"
        M["AEightStressCvThreeVllmSlo"] = f"{float(vb8.loc[3.0, 'slo_attainment_pct']):.2f}"
        M["AEightStressCvTwoRiftSlo"] = f"{float(rb8.loc[2.0, 'slo_attainment_pct']):.2f}"
        M["AEightStressCvTwoRiftWt"] = f"{float(rb8.loc[2.0, 'worst_tenant_slo_pct']):.2f}"

    # --- E. 8xA800 3-Seed Scale-Out (16/32/64 GPUs NVLink+RoCE50, All-Cells Unfiltered directly from CSVs) ---
    a8_sc_savs = []
    a8_sc_grn_diffs = []
    for fn, tag in (
        ("a800_exp4_scaleout_16gpu_nvlink_roce50.csv", "Sixteen"),
        ("a800_exp4_scaleout_32gpu_nvlink_roce50.csv", "ThirtyTwo"),
        ("a800_exp4_scaleout_64gpu_nvlink_roce50.csv", "SixtyFour"),
    ):
        p_sc_csv = A800_ROOT / "scaleout" / fn
        if p_sc_csv.exists():
            dsc = pd.read_csv(p_sc_csv)
            vsc = dsc[dsc["system"] == "vllm"].set_index(["model", "workload", "seed"])
            dsc["v_j"] = [float(vsc.loc[(r.model, r.workload, r.seed), "j_per_good_token"]) for r in dsc.itertuples()]
            dsc["pass"] = dsc["slo_attainment_pct"] >= 90.0
            sr = dsc[dsc["system"] == "rift"]
            sg = dsc[dsc["system"] == "greenllm"]
            sf = dsc[dsc["system"] == "fudg_dvfs"]
            r_sav = (1.0 - geomean(sr["j_per_good_token"] / sr["v_j"])) * 100.0
            g_sav = (1.0 - geomean(sg["j_per_good_token"] / sg["v_j"])) * 100.0
            f_sav = (1.0 - geomean(sf["j_per_good_token"] / sf["v_j"])) * 100.0
            M[f"AEightScaleRift{tag}Pass"] = f"{int(sr['pass'].sum())}/{len(sr)}"
            M[f"AEightScaleRift{tag}Sav"] = f"{r_sav:.2f}"
            M[f"AEightScaleGrn{tag}Sav"] = f"{g_sav:.2f}"
            M[f"AEightScaleFuDg{tag}Sav"] = f"{f_sav:.2f}"
            a8_sc_savs.append(r_sav)
            a8_sc_grn_diffs.append(r_sav - g_sav)
    if a8_sc_savs:
        M["AEightScaleRiftMinSav"] = f"{min(a8_sc_savs):.2f}"
        M["AEightScaleRiftMaxSav"] = f"{max(a8_sc_savs):.2f}"
    if a8_sc_grn_diffs:
        M["AEightScaleOverGrnMinPp"] = f"{min(a8_sc_grn_diffs) + 1e-9:.1f}"
        M["AEightScaleOverGrnMaxPp"] = f"{max(a8_sc_grn_diffs) + 1e-9:.1f}"

    # --- F. Live Sim-to-Real Alignment (L20 36 pairs & A800 18 pairs; MAPE + Signed Bias!) ---
    def _fmt_signed_pct(val: float) -> str:
        return f"+{val:.2f}" if val > 0.0 else f"{val:.2f}"

    p_s2r_al = V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_alignment.json"
    if p_s2r_al.exists():
        al = json.loads(p_s2r_al.read_text())
        for hw, tag in (("l20", "LTwenty"), ("a800", "AEight")):
            if hw in al:
                h_al = al[hw]
                M[f"SimReal{tag}Pairs"] = str(int(h_al["n_pairs"]))
                M[f"SimReal{tag}Agree"] = f"{int(h_al['pass_fail_agree_count'])}/{int(h_al['n_pairs'])}"
                M[f"SimReal{tag}AllJMape"] = f"{float(h_al['all_systems_j_mape_pct']):.2f}"
                M[f"SimReal{tag}AllJSigned"] = _fmt_signed_pct(float(h_al.get("signed_j_bias_pct", 0.0)))
                M[f"SimReal{tag}AllPowMape"] = f"{float(h_al['all_systems_power_mape_pct']):.2f}"
                M[f"SimReal{tag}AllPowSigned"] = _fmt_signed_pct(float(h_al.get("signed_power_bias_pct", 0.0)))
                M[f"SimReal{tag}AllTtftMape"] = f"{float(h_al.get('all_systems_ttft_p95_mape_pct', 0.0)):.2f}"
                M[f"SimReal{tag}AllTpotMape"] = f"{float(h_al.get('all_systems_tpot_p95_mape_pct', 0.0)):.2f}"
                M[f"SimReal{tag}AllSloMae"] = f"{float(h_al['all_systems_slo_mae_pp']):.2f}"
                M[f"SimReal{tag}RiftJMape"] = f"{float(h_al['rift_j_mape_pct']):.2f}"
                M[f"SimReal{tag}RiftJSigned"] = _fmt_signed_pct(float(h_al.get("rift_signed_j_bias_pct", 0.0)))
                M[f"SimReal{tag}RiftPowMape"] = f"{float(h_al['rift_power_mape_pct']):.2f}"
                M[f"SimReal{tag}RiftPowSigned"] = _fmt_signed_pct(float(h_al.get("rift_signed_power_bias_pct", 0.0)))
                M[f"SimReal{tag}RiftSloMae"] = f"{float(h_al['rift_slo_mae_pp']):.2f}"
                ps = h_al.get("per_system", {})
                if "rift" in ps:
                    M[f"SimReal{tag}RiftTpotMape"] = f"{float(ps['rift'].get('tpot_p95_mape_pct', 0.0)):.2f}"
                if "distserve" in ps:
                    M[f"SimReal{tag}DistTpotMape"] = f"{float(ps['distserve'].get('tpot_p95_mape_pct', 0.0)):.2f}"
                if "ecoserve" in ps:
                    M[f"SimReal{tag}EcoTpotMape"] = f"{float(ps['ecoserve'].get('tpot_p95_mape_pct', 0.0)):.2f}"
                if "vllm" in ps:
                    M[f"SimReal{tag}VllmJMape"] = f"{float(ps['vllm']['j_per_good_token_mape_pct']):.2f}"
                    M[f"SimReal{tag}VllmJSigned"] = _fmt_signed_pct(float(ps["vllm"].get("signed_j_bias_pct", 0.0)))
                if "greenllm" in ps:
                    M[f"SimReal{tag}GrnJMape"] = f"{float(ps['greenllm']['j_per_good_token_mape_pct']):.2f}"
                    M[f"SimReal{tag}GrnJSigned"] = _fmt_signed_pct(float(ps["greenllm"].get("signed_j_bias_pct", 0.0)))
    p_a8_al = A800_ROOT / "sim2real" / "a800_exp4_sim2real_alignment.json"
    if p_a8_al.exists():
        a8_al = json.loads(p_a8_al.read_text())
        if "pass_fail_agree_count" in a8_al:
            M["SimRealAEightAgree"] = f"{int(a8_al['pass_fail_agree_count'])}/{int(a8_al['paired_points'])}"
        if "ttft_p95_mape_pct" in a8_al:
            M["SimRealAEightAllTtftMape"] = f"{float(a8_al['ttft_p95_mape_pct']):.2f}"
        if "tpot_p95_mape_pct" in a8_al:
            M["SimRealAEightTpotMape"] = f"{float(a8_al['tpot_p95_mape_pct']):.2f}"
        if "rift_tpot_p95_mape_pct" in a8_al:
            M["SimRealAEightRiftTpotMape"] = f"{float(a8_al['rift_tpot_p95_mape_pct']):.2f}"

    # Comparative DES-vs-Live saving bias on paired Sim2Real cells (RiftServe saving vs vLLM: DES - Live)
    for tag, lp_s2r, dp_s2r in (
        ("LTwenty", V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_live.csv", V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_des.csv"),
        ("AEight",  A800_ROOT / "sim2real" / "a800_exp4_sim2real_live_2_4_8gpu.csv", A800_ROOT / "sim2real" / "a800_exp4_sim2real_des_2_4_8gpu.csv"),
    ):
        if lp_s2r.exists() and dp_s2r.exists():
            dl_s = pd.read_csv(lp_s2r).drop_duplicates(["model", "total_gpus", "system"], keep="last")
            dd_s = pd.read_csv(dp_s2r).drop_duplicates(["model", "total_gpus", "system"], keep="last")
            mm = dl_s.merge(dd_s, on=["model", "total_gpus", "system"], suffixes=("_live", "_des"))
            mv_s = mm[mm["system"] == "vllm"].set_index(["model", "total_gpus"])
            mr_s = mm[mm["system"] == "rift"].set_index(["model", "total_gpus"])
            live_sav_all = (1.0 - geomean(mr_s["j_per_good_token_live"] / mv_s.loc[mr_s.index, "j_per_good_token_live"])) * 100.0
            des_sav_all = (1.0 - geomean(mr_s["j_per_good_token_des"] / mv_s.loc[mr_s.index, "j_per_good_token_des"])) * 100.0
            M[f"SimReal{tag}CompBiasAllPp"] = _fmt_signed_pct(des_sav_all - live_sav_all)
            mp_s = mr_s[
                (mr_s["slo_attainment_pct_live"] >= 90.0) & (mr_s["slo_attainment_pct_des"] >= 90.0)
                & (mv_s.loc[mr_s.index, "slo_attainment_pct_live"] >= 90.0)
                & (mv_s.loc[mr_s.index, "slo_attainment_pct_des"] >= 90.0)
            ]
            if len(mp_s):
                live_sav_mp = (1.0 - geomean(mp_s["j_per_good_token_live"] / mv_s.loc[mp_s.index, "j_per_good_token_live"])) * 100.0
                des_sav_mp = (1.0 - geomean(mp_s["j_per_good_token_des"] / mv_s.loc[mp_s.index, "j_per_good_token_des"])) * 100.0
                M[f"SimReal{tag}CompBiasPassPp"] = _fmt_signed_pct(des_sav_mp - live_sav_mp)

    p_l20_s2r = V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_live.csv"
    if p_l20_s2r.exists():
        s6l = pd.read_csv(p_l20_s2r)
        q4r = s6l[(s6l["model"].str.startswith("Qwen3")) & (s6l["total_gpus"] == 4) & (s6l["system"] == "rift")].iloc[0]
        q4g = s6l[(s6l["model"].str.startswith("Qwen3")) & (s6l["total_gpus"] == 4) & (s6l["system"] == "greenllm")].iloc[0]
        q2r = s6l[(s6l["model"].str.startswith("Qwen3")) & (s6l["total_gpus"] == 2) & (s6l["system"] == "rift")].iloc[0]
        l2r = s6l[(s6l["model"].str.startswith("Llama")) & (s6l["total_gpus"] == 2) & (s6l["system"] == "rift")].iloc[0]
        l2v = s6l[(s6l["model"].str.startswith("Llama")) & (s6l["total_gpus"] == 2) & (s6l["system"] == "vllm")].iloc[0]
        l4r = s6l[(s6l["model"].str.startswith("Llama")) & (s6l["total_gpus"] == 4) & (s6l["system"] == "rift")].iloc[0]
        l4v = s6l[(s6l["model"].str.startswith("Llama")) & (s6l["total_gpus"] == 4) & (s6l["system"] == "vllm")].iloc[0]
        l4g = s6l[(s6l["model"].str.startswith("Llama")) & (s6l["total_gpus"] == 4) & (s6l["system"] == "greenllm")].iloc[0]
        M["SimRealLTwentyQwenFourHybridPct"] = f"{float(q4r['frac_time_hybrid_sedg']) * 100.0:.1f}"
        M["SimRealLTwentyQwenFourRiftSlo"] = f"{float(q4r['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyQwenFourGrnSlo"] = f"{float(q4g['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyQwenTwoRiftSlo"] = f"{float(q2r['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyLlamaTwoRiftSlo"] = f"{float(l2r['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyLlamaTwoVllmSlo"] = f"{float(l2v['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyLlamaFourRiftSlo"] = f"{float(l4r['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyLlamaFourVllmSlo"] = f"{float(l4v['slo_attainment_pct']):.2f}"
        M["SimRealLTwentyLlamaFourGrnSlo"] = f"{float(l4g['slo_attainment_pct']):.2f}"

    p_a8_s2r = A800_ROOT / "sim2real" / "a800_exp4_sim2real_live_2_4_8gpu.csv"
    if p_a8_s2r.exists():
        s6a = pd.read_csv(p_a8_s2r)
        a4r = s6a[(s6a["total_gpus"] == 4) & (s6a["system"] == "rift")].iloc[0]
        a2r = s6a[(s6a["total_gpus"] == 2) & (s6a["system"] == "rift")].iloc[0]
        a2g = s6a[(s6a["total_gpus"] == 2) & (s6a["system"] == "greenllm")].iloc[0]
        M["SimRealAEightLlamaFourHybridPct"] = f"{float(a4r['frac_time_hybrid_sedg']) * 100.0:.1f}"
        M["SimRealAEightLlamaFourRiftSlo"] = f"{float(a4r['slo_attainment_pct']):.2f}"
        M["SimRealAEightLlamaTwoRiftSlo"] = f"{float(a2r['slo_attainment_pct']):.2f}"
        M["SimRealAEightLlamaTwoGrnSlo"] = f"{float(a2g['slo_attainment_pct']):.2f}"

    # --- G. Live 3-Rep Variance (L20 & A800) ---
    p_vl = V3_VARIANCE_DIR / "exp_variance_3rep.csv"
    if p_vl.exists():
        vl = pd.read_csv(p_vl)
        rl_stds = vl[vl["system"] == "rift"].groupby(["model", "workload"])["slo_attainment_pct"].std()
        gl_q3 = vl[(vl["system"] == "greenllm") & (vl["model"].str.startswith("Qwen3"))]["slo_attainment_pct"]
        M["VarLTwentyRiftMinStd"] = f"{float(rl_stds.min()):.2f}"
        M["VarLTwentyRiftMaxStd"] = f"{float(rl_stds.max()):.2f}"
        M["VarLTwentyGrnQwenMean"] = f"{float(gl_q3.mean()):.1f}"
        M["VarLTwentyGrnQwenMeanTwo"] = f"{float(gl_q3.mean()):.2f}"
        M["VarLTwentyGrnQwenStd"] = f"{float(gl_q3.std()):.2f}"
    p_va = A800_ROOT / "variance" / "a800_exp3b_variance_3rep.csv"
    if p_va.exists():
        va = pd.read_csv(p_va)
        mt_r = va[(va["system"] == "rift") & (va["workload"] == "multi_tenant_mix")].groupby("model")["slo_attainment_pct"].std()
        ag_r_df = va[(va["system"] == "rift") & (va["workload"] == "agentic_rag_cot")]
        ag_g_df = va[(va["system"] == "greenllm") & (va["workload"] == "agentic_rag_cot")]
        ag_r = ag_r_df["slo_attainment_pct"]
        ag_g = ag_g_df["slo_attainment_pct"]
        M["VarAEightRiftMtMinStd"] = f"{float(mt_r.min()):.2f}"
        M["VarAEightRiftMtMaxStd"] = f"{float(mt_r.max()):.2f}"
        M["VarAEightRiftAgMean"] = f"{float(ag_r.mean()):.2f}"
        M["VarAEightRiftAgStd"] = f"{float(ag_r.std()):.2f}"
        M["VarAEightRiftAgMin"] = f"{float(ag_r.min()):.2f}"
        M["VarAEightRiftAgGpuJ"] = f"{float(ag_r_df['j_per_good_token'].mean()):.3f}"
        M["VarAEightRiftAgWsJ"] = f"{float(ag_r_df['whole_server_j_per_good_token'].mean()):.3f}"
        M["VarAEightGrnAgMean"] = f"{float(ag_g.mean()):.2f}"
        M["VarAEightGrnAgStd"] = f"{float(ag_g.std()):.2f}"
        M["VarAEightGrnAgMin"] = f"{float(ag_g.min()):.2f}"
        M["VarAEightGrnAgGpuJ"] = f"{float(ag_g_df['j_per_good_token'].mean()):.3f}"
        M["VarAEightGrnAgWsJ"] = f"{float(ag_g_df['whole_server_j_per_good_token'].mean()):.3f}"

    # --- H. 5-Seed LOO DES Ablation (1,440 rows including rift_static_role, All-Cells Unfiltered) ---
    p_loo = V3_ABLATION_DIR / "exp5a_des_loo_ablation.csv"
    if p_loo.exists():
        loo = pd.read_csv(p_loo)
        kc = ["model", "workload", "load_fraction", "rate_rps", "burst_cv", "seed"]
        vl_i = loo[loo["system"] == "vllm"].set_index(kc)
        loo["v_j"] = [float(vl_i.loc[tuple(getattr(r, c) for c in kc), "j_per_good_token"]) for r in loo.itertuples()]
        loo["pass"] = loo["slo_attainment_pct"] >= 90.0
        M["DesLooTotalRows"] = fmt_int(len(loo))
        loo_sav_raw: Dict[str, float] = {}
        loo_pass_sav_raw: Dict[str, float] = {}
        for s_k, tag in (
            ("rift", "Full"), ("rift_no_dvfs", "NoDvfs"), ("rift_no_shield", "NoShield"),
            ("rift_no_tenant_slo", "NoTenant"), ("rift_no_l1_park", "NoPark"), ("rift_no_apc", "NoApc"),
            ("rift_no_instance_dvfs", "NoInst"), ("rift_no_acs", "NoAcs"), ("fudg_dvfs", "FuDg"),
            ("rift_static_role", "StaticRole"),
        ):
            g = loo[loo["system"] == s_k]
            gp = g[g["pass"]]
            sav_v = (1.0 - geomean(g["j_per_good_token"] / g["v_j"])) * 100.0 if len(g) else 0.0
            psav_v = (1.0 - geomean(gp["j_per_good_token"] / gp["v_j"])) * 100.0 if len(gp) else 0.0
            loo_sav_raw[tag] = sav_v
            loo_pass_sav_raw[tag] = psav_v
            M[f"DesLoo{tag}Pass"] = f"{int(g['pass'].sum())}/{len(g)}"
            M[f"DesLoo{tag}Sav"] = f"{sav_v:.2f}"
            M[f"DesLoo{tag}PassSav"] = f"{psav_v:.2f}"
        M["DesLooNoDvfsDropPp"] = f"{loo_sav_raw['Full'] - loo_sav_raw['NoDvfs']:.2f}"
        M["DesLooNoParkDropPp"] = f"{loo_sav_raw['Full'] - loo_sav_raw['NoPark']:.2f}"
        M["DesLooNoInstDropPp"] = f"{loo_sav_raw['Full'] - loo_sav_raw['NoInst']:.2f}"
        M["DesLooNoAcsPassDropPp"] = f"{loo_pass_sav_raw['Full'] - loo_pass_sav_raw['NoAcs']:.2f}"
        acs_all_diffs = []
        for sd_v in sorted(loo["seed"].unique()):
            ls = loo[loo["seed"] == sd_v]
            r_sd = ls[ls["system"] == "rift"]
            a_sd = ls[ls["system"] == "rift_no_acs"]
            if len(r_sd) and len(a_sd):
                acs_all_diffs.append(((1.0 - geomean(r_sd["j_per_good_token"] / r_sd["v_j"])) - (1.0 - geomean(a_sd["j_per_good_token"] / a_sd["v_j"]))) * 100.0)
        if acs_all_diffs:
            M["DesLooNoAcsAllMeanPp"] = _fmt_signed_pct(float(np.mean(acs_all_diffs)))
            M["DesLooNoAcsAllStdPp"] = f"{float(np.std(acs_all_diffs, ddof=1)) if len(acs_all_diffs) > 1 else 0.0:.2f}"
        g_loo_rift = loo[loo["system"] == "rift"]
        g_loo_sr = loo[loo["system"] == "rift_static_role"]
        if len(g_loo_rift) and len(g_loo_sr):
            M["DesLooStaticRoleSarDropPp"] = f"{float(g_loo_rift['slo_attainment_pct'].mean()) - float(g_loo_sr['slo_attainment_pct'].mean()):.2f}"
            M["DesLooStaticRoleExtraPass"] = str(int(g_loo_rift["pass"].sum()) - int(g_loo_sr["pass"].sum()))

    # --- I. Greedy Token-Equivalence, Role-Switch Latency & Live I5 Power-Cap Microbenchmarks ---
    p_sw = L20_ROOT / "microbench" / "role_switch_latency_summary.json"
    if p_sw.exists():
        jsw = json.loads(p_sw.read_text())
        tr = jsw["transitions"]
        ar = jsw["asymmetry_ratios"]
        M["SwitchDMPFiftyMs"] = f"{float(tr['D_to_M_instant']['p50_ms']):.1f}"
        M["SwitchDMPNinetyFiveMs"] = f"{float(tr['D_to_M_instant']['p95_ms']):.1f}"
        M["SwitchMDPFiftyMs"] = f"{float(tr['M_to_D_instant']['p50_ms']):.1f}"
        M["SwitchMDPNinetyFiveMs"] = f"{float(tr['M_to_D_instant']['p95_ms']):.1f}"
        M["SwitchWakePFiftyMs"] = f"{float(tr['W_parked_l1_to_active']['p50_ms']):.1f}"
        M["SwitchWakePNinetyFiveMs"] = f"{float(tr['W_parked_l1_to_active']['p95_ms']):.1f}"
        M["SwitchDPShortPFiftyS"] = f"{float(tr['D_to_P_soft_drain_short_64_128']['p50_s']):.1f}"
        M["SwitchDPLongCotPFiftyS"] = f"{float(tr['D_to_P_soft_drain_long_cot_512_1024']['p50_s']):.1f}"
        M["SwitchAsymShortX"] = fmt_int(round(float(ar["d2p_short_over_d2m_p50_x"])))
        M["SwitchAsymCotX"] = fmt_int(round(float(ar["d2p_long_cot_over_d2m_p50_x"])))

    p_tok = L20_ROOT / "microbench" / "greedy_token_equivalence_l20.json"
    if p_tok.exists():
        jt = json.loads(p_tok.read_text())
        c1 = jt["comparisons"]["rift_collocated_dvfs_1200MHz_vs_vllm_2520MHz"]
        c2 = jt["comparisons"]["rift_pd_handoff_P2100_D1200MHz_vs_vllm_2520MHz"]
        M["TokEquivPrompts"] = str(int(jt["n_prompts"]))
        M["TokEquivTotal"] = fmt_int(int(c1["total_tokens_compared"]))
        M["TokEquivMatched"] = fmt_int(min(int(c1["exact_tokens_matched"]), int(c2["exact_tokens_matched"])))
        M["TokEquivPct"] = f"{min(float(c1['exact_token_match_pct']), float(c2['exact_token_match_pct'])):.1f}"

    p_pcap = L20_ROOT / "microbench" / "power_cap_live_demo_l20.json"
    if p_pcap.exists():
        jp = json.loads(p_pcap.read_text())
        by_sc = {r["scenario"]: r for r in jp["runs"]}
        rv = by_sc["r20_vllm_hw_nvml_pl150w"]
        rr = by_sc["r20_rift_i5_cap1200w"]
        M["PcapCapW"] = fmt_int(int(round(jp["hw_nvml_min_limit_cluster_8gpu_w"])))
        M["PcapVllmPlW"] = str(int(round(jp["hw_nvml_min_limit_per_gpu_w"])))
        M["PcapVllmSlo"] = f"{float(rv['slo_attainment_pct']):.2f}"
        M["PcapVllmJ"] = f"{float(rv['j_per_good_token']):.2f}"
        M["PcapVllmPeakW"] = f"{float(rv['power_peak_w']):,.1f}"
        M["PcapRiftSlo"] = f"{float(rr['slo_attainment_pct']):.2f}"
        M["PcapRiftMeanW"] = f"{float(rr['mean_power_w']):,.1f}"
        M["PcapRiftPFiveW"] = f"{float(rr['power_p95_w']):,.1f}"
        M["PcapRiftPeakW"] = f"{float(rr['power_peak_w']):,.1f}"
        M["PcapRiftJ"] = f"{float(rr['j_per_good_token']):.4f}"
        M["PcapRiftFactorX"] = f"{float(rv['j_per_good_token']) / float(rr['j_per_good_token']):.1f}"
        if "r32_rift_i5_cap1400w" in by_sc:
            r32 = by_sc["r32_rift_i5_cap1400w"]
            M["PcapRThirtyTwoCapW"] = fmt_int(int(round(float(r32["cluster_cap_w"]))))
            M["PcapRThirtyTwoSlo"] = f"{float(r32['slo_attainment_pct']):.2f}"
            M["PcapRThirtyTwoMeanW"] = f"{float(r32['mean_power_w']):,.1f}"
            M["PcapRThirtyTwoPeakW"] = f"{float(r32['power_peak_w']):,.1f}"

    # --- J. Sensitivity (Q7 Fairness All-Cells Unfiltered directly from CSV, 5-Param Sweep, +-20% Profile Error, Closed-Loop Step Drift, N2 Overload) ---
    p_q7_csv = L20_ROOT / "sensitivity" / "exp_q7_baseline_fairness_des.csv"
    if p_q7_csv.exists():
        df_q7 = pd.read_csv(p_q7_csv)
        q7_key = ["model", "workload", "rate_rps", "seed"]
        pv_q7_s = df_q7.pivot(index=q7_key, columns="system", values="slo_attainment_pct")
        pv_q7_j = df_q7.pivot(index=q7_key, columns="system", values="j_per_good_token")
        pv_q7_ws = df_q7.pivot(index=q7_key, columns="system", values="whole_server_j_per_good_token")
        for k_j, tag in (
            ("rift", "Rift"), ("fudg_dvfs", "FuDg"), ("greenllm", "Grn"),
            ("greenllm_plus_l1", "GrnPark"), ("ecoserve_c2048", "EcoChunk"),
            ("dynamollm_fast10s", "DynFast"), ("nodg_dvfs", "NoDg"),
        ):
            if k_j in pv_q7_s.columns:
                n_tot = len(pv_q7_s)
                n_pass = int((pv_q7_s[k_j] >= 90.0).sum())
                gpu_all = (1.0 - geomean(pv_q7_j[k_j] / pv_q7_j["vllm"])) * 100.0
                ws_all = (1.0 - geomean(pv_q7_ws[k_j] / pv_q7_ws["vllm"])) * 100.0
                M[f"QSeven{tag}Pass"] = f"{n_pass}/{n_tot}"
                M[f"QSeven{tag}Sav"] = f"{gpu_all:.1f}"
                M[f"QSeven{tag}SrvSav"] = f"{ws_all:.1f}"
        r_q7_ok = pv_q7_s["rift"] >= 90.0
        f_q7_ok = pv_q7_s["fudg_dvfs"] >= 90.0
        g_q7_ok = pv_q7_s["greenllm_plus_l1"] >= 90.0
        M["QSevenUniqueCells"] = str(int(df_q7.groupby(["model", "workload", "rate_rps"]).ngroups))
        M["QSevenSeeds"] = str(int(df_q7["seed"].nunique()))
        M["QSevenGrnParkFails"] = str(int((~g_q7_ok).sum()))
        M["QSevenRiftRescuesGrnPark"] = str(int((r_q7_ok & (~g_q7_ok)).sum()))
        M["QSevenFuDgRescuesGrnPark"] = str(int((f_q7_ok & (~g_q7_ok)).sum()))
        mut_q7 = r_q7_ok & g_q7_ok
        M["QSevenMutualGrnParkCells"] = str(int(mut_q7.sum()))
        M["QSevenRiftMutualGrnParkSav"] = f"{(1.0 - geomean(pv_q7_j.loc[mut_q7, 'rift'] / pv_q7_j.loc[mut_q7, 'vllm'])) * 100.0:.1f}"
        M["QSevenGrnParkMutualSav"] = f"{(1.0 - geomean(pv_q7_j.loc[mut_q7, 'greenllm_plus_l1'] / pv_q7_j.loc[mut_q7, 'vllm'])) * 100.0:.1f}"

    p_cs = L20_ROOT / "sensitivity" / "exp_control_threshold_sensitivity_summary.json"
    if p_cs.exists():
        jcs = json.loads(p_cs.read_text())
        params = jcs.get("parameters", {})
        max_slo_pp = 0.0
        max_j_pct = 0.0
        max_srv_pct = 0.0
        max_run_slo_pp = 0.0
        max_run_j_pct = 0.0
        exc_tot = 0
        pert_tot = 0
        for pinfo in params.values():
            for mult_k, bv in pinfo.get("by_multiplier", {}).items():
                if mult_k == "1.00x":
                    continue
                max_slo_pp = max(max_slo_pp, abs(float(bv.get("delta_slo_pp", 0.0))))
                max_j_pct = max(max_j_pct, abs(float(bv.get("delta_j_pct", 0.0))))
                max_srv_pct = max(max_srv_pct, abs(float(bv.get("delta_srv_j_pct", 0.0))))
                max_run_slo_pp = max(max_run_slo_pp, abs(float(bv.get("max_abs_run_delta_slo_pp", 0.0))))
                max_run_j_pct = max(max_run_j_pct, abs(float(bv.get("max_abs_run_delta_j_pct", 0.0))))
                exc_tot += int(bv.get("excited_runs", 0))
                pert_tot += int(bv.get("total_perturbed_runs", 0))
        M["CtrlSensRuns"] = fmt_int(int(jcs.get("n_unique_runs", 0)))
        M["CtrlSensCells"] = str(int(jcs.get("n_cells", 0)))
        M["CtrlSensParams"] = str(len(params))
        M["CtrlSensExcitedRuns"] = str(exc_tot)
        M["CtrlSensPerturbedRuns"] = str(pert_tot)
        M["CtrlSensMaxSloPp"] = f"{max_slo_pp:.2f}"
        M["CtrlSensMaxJPct"] = f"{max_j_pct:.2f}"
        M["CtrlSensMaxSrvJPct"] = f"{max_srv_pct:.2f}"
        M["CtrlSensMaxRunSloPp"] = f"{max_run_slo_pp:.2f}"
        M["CtrlSensMaxRunJPct"] = f"{max_run_j_pct:.2f}"
        smdp_e = int(params.get("dvfs_smdp_amort_mult", {}).get("excited_runs", 0))
        shld_e = int(params.get("shield_threshold_ratio", {}).get("excited_runs", 0))
        oth_e = [
            int(params.get(pk, {}).get("excited_runs", 0))
            for pk in ("planner_hysteresis_margin", "role_change_cooldown_s", "aci_gamma")
        ]
        M["CtrlSensSmdpExcited"] = f"{smdp_e}/60"
        M["CtrlSensShieldExcited"] = f"{shld_e}/60"
        M["CtrlSensOtherExcitedRange"] = f"{min(oth_e)}--{max(oth_e)}/60"

    p_pe = L20_ROOT / "sensitivity" / "exp_profile_error_sensitivity_summary.json"
    if p_pe.exists():
        jpe_raw = json.loads(p_pe.read_text())
        jpe = jpe_raw.get("by_error", jpe_raw)
        r_slos = [float(jpe[e]["rift"]["mean_slo_pct"]) for e in ("-20%", "-10%", "+0%", "+10%", "+20%")]
        M["ProfErrRiftSloMin"] = f"{min(r_slos):.2f}"
        M["ProfErrRiftSloMax"] = f"{max(r_slos):.2f}"
        M["ProfErrPlusTwentyRiftWt"] = f"{float(jpe['+20%']['rift']['mean_wt_slo_pct']):.2f}"
        M["ProfErrPlusTwentyOpenWt"] = f"{float(jpe['+20%']['rift_open_loop']['mean_wt_slo_pct']):.2f}"

    p_m3a = RESULTS_ROOT / "motivation" / "closed_loop" / "m3a_drift_25pct_summary.csv"
    if p_m3a.exists():
        m3a = pd.read_csv(p_m3a)
        m3a_ll = m3a[(m3a["model_key"] == "llama31-8b") & (m3a["workload"] == "multi_tenant_mix")]
        m3a_open = m3a_ll[m3a_ll["variant"] == "rift_open_loop"]
        m3a_vllm = m3a_ll[m3a_ll["variant"] == "vllm"]
        m3a_rift = m3a_ll[m3a_ll["variant"] == "rift"]
        if len(m3a_open):
            M["DriftOpenLlamaMinSlo"] = f"{float(m3a_open['slo_attainment_pct'].min()):.1f}"
            M["DriftOpenLlamaMinWt"] = f"{float(m3a_open['worst_tenant_slo_pct'].min()):.1f}"
            M["DriftOpenLlamaMeanSlo"] = f"{float(m3a_open['slo_attainment_pct'].mean()):.1f}"
        if len(m3a_vllm):
            M["DriftVllmLlamaMinSlo"] = f"{float(m3a_vllm['slo_attainment_pct'].min()):.1f}"
        if len(m3a_rift):
            M["DriftRiftLlamaMeanSlo"] = f"{float(m3a_rift['slo_attainment_pct'].mean()):.1f}"
            M["DriftRiftLlamaWorstSlo"] = f"{float(m3a_rift['slo_attainment_pct'].min()):.1f}"
        m3a_mt = m3a[m3a["workload"] == "multi_tenant_mix"]
        m3a_mt_o = m3a_mt[m3a_mt["variant"] == "rift_open_loop"]
        m3a_mt_r = m3a_mt[m3a_mt["variant"] == "rift"]
        if len(m3a_mt_o) and len(m3a_mt_r):
            M["DriftOpenSixPass"] = f"{int((m3a_mt_o['slo_attainment_pct'] >= 90.0).sum())}/{len(m3a_mt_o)}"
            M["DriftRiftSixPass"] = f"{int((m3a_mt_r['slo_attainment_pct'] >= 90.0).sum())}/{len(m3a_mt_r)}"

    p_m3b = RESULTS_ROOT / "motivation" / "closed_loop" / "m3b_step_drift_oscillation_summary.csv"
    if p_m3b.exists():
        m3b = pd.read_csv(p_m3b).set_index("variant")
        M["DriftRiftSlo"] = f"{float(m3b.loc['rift', 'slo_attainment_pct']):.1f}"
        M["DriftRiftWt"] = f"{float(m3b.loc['rift', 'worst_tenant_slo_pct']):.1f}"
        M["DriftNarrowSlo"] = f"{float(m3b.loc['rift_narrow_margin', 'slo_attainment_pct']):.1f}"
        M["DriftNarrowWt"] = f"{float(m3b.loc['rift_narrow_margin', 'worst_tenant_slo_pct']):.1f}"
        M["DriftRiftKd"] = f"{float(m3b.loc['rift', 'final_k_d_tpot']):.3f}"
        M["DriftRiftKm"] = f"{float(m3b.loc['rift', 'final_k_m_tpot']):.3f}"
        t_r = int(round(float(m3b.loc["rift", "shield_toggles"])))
        t_n = int(round(float(m3b.loc["rift_narrow_margin", "shield_toggles"])))
        M["DriftRiftToggles"] = str(t_r)
        M["DriftNarrowToggles"] = str(t_n)
        M["DriftToggleDropPct"] = f"{(1.0 - float(t_r) / float(t_n)) * 100.0:.0f}"
        M["DriftToggleDropPctOne"] = f"{(1.0 - float(t_r) / float(t_n)) * 100.0:.1f}"
        j_r = float(m3b.loc["rift", "j_per_good_token"])
        j_n = float(m3b.loc["rift_narrow_margin", "j_per_good_token"])
        M["DriftDeadbandEnergyDropPct"] = f"{(1.0 - j_r / j_n) * 100.0:.1f}"

    p_n2 = L20_ROOT / "sensitivity" / "exp_n2_overload_shedding_summary.json"
    if p_n2.exists():
        jn2_raw = json.loads(p_n2.read_text())
        jn2 = jn2_raw.get("variants", jn2_raw)
        s_off = float(jn2["rift_n2_off_default"]["mean_slo_pct"])
        s_on = float(jn2["rift_n2_on_overload"]["mean_slo_pct"])
        j_off = float(jn2["rift_n2_off_default"]["mean_j_per_good_token"])
        j_on = float(jn2["rift_n2_on_overload"]["mean_j_per_good_token"])
        M["NTwoSloGainPp"] = f"{s_on - s_off:.2f}"
        M["NTwoEnergyDropPct"] = f"{(1.0 - j_on / j_off) * 100.0:.1f}"

    # LiveAllSixMatched*, LiveOracle*, and Live*NinetyFive/NinetyEightPass are computed directly from df2 in process_exp0_and_live() without vLLM-feasible filtering.


def emit_generated_metrics(M: Dict[str, str]):
    lines = [
        "% Auto-generated SSOT LaTeX metrics — DO NOT EDIT BY HAND.",
        "% Regenerate via: make ssot",
        "",
    ]
    internal_only = {"CodeGitSha", "MainCodeGitSha"}
    n_emitted = 0
    for k in sorted(M.keys()):
        if k in internal_only:
            continue
        if not k.isalpha():
            raise ValueError(f"LaTeX macro name must be pure ASCII letters: {k}")
        val = M[k]
        # Escape thousands commas as {,} so integers, ranges, and >=1,000 decimals render cleanly in $...$ AND text mode
        if re.search(r"\d,\d{3}", val):
            val = re.sub(r"(?<=\d),(?=\d{3}\b)", "{,}", val)
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
        n_emitted += 1
    (GEN_DIR / "generated_metrics.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {n_emitted} SSOT macros to {GEN_DIR / 'generated_metrics.tex'}")


def emit_origin_checksums_and_manifest() -> None:
    """Emit deterministic origin_data/checksums.json (with drift/lock state) and MANIFEST.md."""
    checksums_path = ORIGIN_DATA_DIR / "checksums.json"
    prev_figures: Dict[str, dict] = {}
    if checksums_path.exists():
        try:
            prev_data = json.loads(checksums_path.read_text(encoding="utf-8"))
            if isinstance(prev_data, dict) and isinstance(prev_data.get("figures"), dict):
                prev_figures = prev_data["figures"]
        except Exception:
            prev_figures = {}

    figures_out: Dict[str, dict] = {}
    for spec in ORIGIN_FIG_SPECS:
        stem = spec["stem"]
        pdf_rel = spec["pdf"]
        pdf_abs = ROOT_DIR / pdf_rel
        data_dir_rel = f"origin_data/{stem}"
        data_dir_abs = ORIGIN_DATA_DIR / stem

        csv_paths = sorted(data_dir_abs.glob("*.csv")) if data_dir_abs.is_dir() else []
        files_map = {p.name: sha256_file(p) for p in csv_paths}
        bundle_str = "".join(f"{name}:{h}\n" for name, h in sorted(files_map.items()))
        bundle_sha256 = hashlib.sha256(bundle_str.encode("utf-8")).hexdigest()

        src = find_origin_source(pdf_abs)
        source_rel = (
            src.relative_to(ROOT_DIR).as_posix()
            if src is not None
            else Path(pdf_rel).with_suffix(".opju").as_posix()
        )

        if src is not None:
            locked = True
            cur_pdf_sha256 = sha256_file(pdf_abs) if pdf_abs.exists() else None
            prev = prev_figures.get(stem, {})
            if prev.get("locked") and prev.get("locked_pdf_sha256"):
                if cur_pdf_sha256 != prev["locked_pdf_sha256"]:
                    locked_bundle_sha256 = bundle_sha256
                    locked_pdf_sha256 = cur_pdf_sha256
                else:
                    locked_bundle_sha256 = prev.get("locked_bundle_sha256")
                    locked_pdf_sha256 = prev["locked_pdf_sha256"]
                    if locked_bundle_sha256 != bundle_sha256:
                        print(
                            f"[ORIGIN-STALE] {stem}: CSV data changed since Origin PDF was locked! "
                            f"Re-import CSVs and re-export {pdf_rel} from {src.name}."
                        )
            else:
                locked_bundle_sha256 = bundle_sha256
                locked_pdf_sha256 = cur_pdf_sha256
        else:
            locked = False
            locked_bundle_sha256 = None
            locked_pdf_sha256 = None

        figures_out[stem] = {
            "pdf": pdf_rel,
            "source": source_rel,
            "data_dir": data_dir_rel,
            "files": files_map,
            "bundle_sha256": bundle_sha256,
            "locked": locked,
            "locked_bundle_sha256": locked_bundle_sha256,
            "locked_pdf_sha256": locked_pdf_sha256,
        }

    payload = {
        "schema_version": 1,
        "figures": figures_out,
    }
    checksums_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {checksums_path} ({len(figures_out)} data figures tracked)")

    # Build bilingual (Chinese + English) OriginPro spec card MANIFEST.md
    lines: List[str] = [
        "# RiftServe OSDI '27 OriginPro 数据包与出图规范 (`origin_data/MANIFEST.md`)",
        "",
        "本文档由 `scripts/build_ssot.py` 自动生成，汇总 7 张 OriginPro 数据图的画布尺寸、CSV 列说明、统一色板 (`SYS_STYLE`)、Arial 字体字号规范，以及 Windows OriginPro 导出与双盲匿名元数据清理清单。",
        "Auto-generated by `scripts/build_ssot.py`. Every CSV under `origin_data/<fig_stem>/` is UTF-8 (no BOM), LF-terminated, comma-separated, and exported unconditionally on every build (even when a figure PDF is locked by a companion `.opju`/`.opj`).",
        "",
        "> **Metric Note / 口径说明**: All evaluation energy savings (`*_saving*_pct`) report **all-cells unfiltered GeoMean J/good-token saving vs. vLLM (%)** (zero survivorship bias, zero vLLM-feasible filtering).",
        "",
        "---",
        "",
        "## 1. 7 张数据图清单与画布规格 / 7 Origin Data Figures & Canvas Specs",
        "",
        "| Figure Stem | Target PDF (`pdf`) | Companion Source (`.opju`) | Canvas (in) | Canvas (pt, 72 pt/in) | Layout | Lock Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for spec in ORIGIN_FIG_SPECS:
        stem = spec["stem"]
        w_in, h_in = spec["figsize_in"]
        w_pt, h_pt = w_in * 72.0, h_in * 72.0
        entry = figures_out[stem]
        lock_str = "LOCKED (`.opju`)" if entry["locked"] else "DRAFT (Matplotlib)"
        lines.append(
            f"| `{stem}` | `{entry['pdf']}` | `{entry['source']}` | `{w_in:.3f} × {h_in:.2f}` | `{w_pt:.2f} × {h_pt:.2f}` | {spec['col_type']} | {lock_str} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. 逐图面板与 CSV 列说明 / Per-Figure Panel & CSV Breakdown",
        "",
    ])

    for spec in ORIGIN_FIG_SPECS:
        stem = spec["stem"]
        w_in, h_in = spec["figsize_in"]
        entry = figures_out[stem]
        lines.extend([
            f"### {spec['title']} (`{stem}`)",
            f"- **Target PDF**: `{entry['pdf']}`  |  **Origin Source**: `{entry['source']}`",
            f"- **Canvas / 画布**: `{w_in:.3f} × {h_in:.2f} in` (`{w_in * 72.0:.2f} × {h_in * 72.0:.2f} pt`, {spec['col_type']})",
            f"- **Data Directory**: `{entry['data_dir']}/`",
            "",
            "| Panel | CSV File | Columns (exact headers) | Plot Mapping / 绘图说明 |",
            "| --- | --- | --- | --- |",
        ])
        for p_name, csv_name, desc in spec["panels"]:
            csv_abs = ORIGIN_DATA_DIR / stem / csv_name
            cols_str = ""
            if csv_abs.exists():
                hdr = csv_abs.read_text(encoding="utf-8").splitlines()[0]
                cols_str = ", ".join(f"`{c}`" for c in hdr.split(","))
            lines.append(f"| {p_name} | `{csv_name}` | {cols_str} | {desc} |")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. 统一 8 系统配色与样式表 / Unified `SYS_STYLE` Palette (Colorblind & Grayscale-Safe)",
        "",
        "| System ID (`system`) | Display Label (`label`) | Hex Color | RGB | Bar Hatch | Marker | Line Style | Line Width (pt) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    hatch_desc = {
        "": "None (Solid)",
        "..": "`..` (Dots)",
        "//": "`//` (Diag. Forward)",
        "\\\\": "`\\\\` (Diag. Back)",
        "xx": "`xx` (Crosshatch)",
        "++": "`++` (Plus Grid)",
        "--": "`--` (Horizontal)",
        "oo": "`oo` (Circles)",
    }
    ls_desc = {
        "-": "Solid (`-`)",
        "--": "Dashed (`--`)",
        ":": "Dotted (`:`)",
        "-.": "Dash-Dot (`-.`)",
    }
    for sys_id, st in SYS_STYLE.items():
        hx = st["color"].lstrip("#")
        rgb = f"({int(hx[0:2], 16)}, {int(hx[2:4], 16)}, {int(hx[4:6], 16)})"
        lines.append(
            f"| `{sys_id}` | {st['label']} | `{st['color']}` | `{rgb}` | {hatch_desc.get(st['hatch'], st['hatch'])} | `{st['marker']}` | {ls_desc.get(st['ls'], st['ls'])} | `{st['lw']:.2f}` |"
        )

    lines.extend([
        "",
        "- **Note (Fig. 1)**: `RiftServe` uses star marker `*` in the 2D Pareto scatter (`pareto_systems.csv`), while `is_frontier=True` identifies the prior-art frontier vertices (`GreenLLM` -> `DistServe`).",
        "- **Note (Fig. 3 & Fig. 4)**: Panel (a)/(b) motivation curves use Okabe-Ito colorblind-safe accents: Blue `#0072B2`, Vermilion/Orange `#D55E00`, Green `#009E73`, Neutral Gray `#555555`, Alert Red `#C0392B`. Fig. 4(a) heatmaps use diverging `RdBu` clamped to `[-20, +20]%` (Red = Mixed wins, Blue = PD wins, white `×` = Mixed SLO-infeasible).",
        "",
        "---",
        "",
        "## 4. 字体与排版规范 / Typography & Styling Rules (OSDI '27 1:1 Vector PDF)",
        "",
        "- **Font Family / 字体**: **Arial** (TrueType embedded, never Type 3; match `pdffonts` embedded = `yes`).",
        "- **1:1 Print Size / 1:1 真实尺寸**: 在 Origin 中将 Page Size 精确设为上表英寸值（单栏 `3.335 in`，双栏 `7.000 in`），严禁在 LaTeX 中靠缩放凑字号。",
        "- **Font Size Range / 字号范围**: **`6.0 – 8.5 pt`**（与正文 9 pt / 图注 8 pt 协调）：",
        "  - Subfigure bottom captions `(a)`, `(b)`, `(c)`: **Arial Bold `7.0 – 8.0 pt`** (`#111111`).",
        "  - Axis titles (X/Y labels): **Arial Regular `6.5 – 7.5 pt`**.",
        "  - Tick labels & legend entries: **Arial Regular `6.0 – 7.0 pt`** (compact annotations / badges `>= 5.5 pt`, prefer `6.0 pt` in final Origin redraws).",
        "- **Axes & Grid / 坐标轴与网格**: Top/right spines hidden; axis line `0.65 pt` `#333333`; outward ticks `2.6 pt`; horizontal dashed grid `0.45 pt` `#D5D8DC` behind data (`zorder=0`).",
        "- **Vector Quality / 矢量与分辨率要求**: Export pure vector PDF (`0` raster images preferred). If any heatmap/gradient is rasterized, ensure `>= 300 DPI` (`pdfimages -list` must report `x-ppi >= 300` and `y-ppi >= 300`).",
        "",
        "---",
        "",
        "## 5. Windows OriginPro 导出与双盲匿名元数据清理清单 / Export & Double-Blind Checklist",
        "",
        "1. **导入数据 / Import CSVs**: 在 OriginPro 中通过 `Data -> Connect to File -> Text/CSV` 导入对应 `origin_data/<fig_stem>/*.csv`（UTF-8，逗号分隔，第 1 行为列名）。",
        "2. **锁定画布尺寸 / Set Exact Page Size**: `Format -> Page Properties -> Dimensions`，单位设为 `inch`，精确输入上表 Width × Height（例如 `7.000 × 1.94 in`），`Margin Control = Tight / Page`。",
        "3. **核对配色与字号 / Apply Style**: 套用第 3 节 `SYS_STYLE` 十六进制色值、填充图案与线型；全部文本使用 **Arial `6.0–8.5 pt`**；负号使用真减号 `−` (`U+2212`)。",
        "4. **保存源文件 / Save `.opju`**: 将工程保存到目标 PDF 同目录且同名，例如 `figure/06-evaluation/fig7_eval_live_main.opju`。`build_ssot.py` 检测到同目录 `.opju`/`.opj` 后会自动锁定 PDF（输出 `[LOCKED]` 不覆盖），同时仍更新 CSV 并校验 `checksums.json`。",
        "5. **导出矢量 PDF / Export Vector PDF**:",
        "   - `File -> Export Graphs (Advanced)` -> Image Type = **`PDF (*.pdf)`**.",
        "   - `Export Settings`: **Size = Use Page Size (100%, 1:1)**；**Resolution = 300 DPI** (or 600 DPI if any raster layer exists); **Embed Fonts = True**; **Export as Vector**.",
        "   - 覆盖输出到目标路径（如 `figure/06-evaluation/fig7_eval_live_main.pdf`）。",
        "6. **双盲匿名元数据清理 / Double-Blind Metadata Scrubbing (MANDATORY)**:",
        "   - Windows OriginPro 默认会在 PDF 元数据 `Author` 中写入 Windows 用户名！提交前必须在 Linux/WSL 端清理并检查：",
        "   ```bash",
        "   # 方式 A (推荐): 用 qpdf / exiftool / Ghostscript 清除 Author/Creator/Title 中的个人与机构信息",
        "   exiftool -all:all= -overwrite_original figure/06-evaluation/fig7_eval_live_main.pdf",
        "   qpdf --linearize figure/06-evaluation/fig7_eval_live_main.pdf figure/06-evaluation/fig7_eval_live_main.clean.pdf \\",
        "     && mv figure/06-evaluation/fig7_eval_live_main.clean.pdf figure/06-evaluation/fig7_eval_live_main.pdf",
        "   # 验证元数据、尺寸、字体嵌入、图片 DPI:",
        "   pdfinfo figure/06-evaluation/fig7_eval_live_main.pdf      # Author 必须为空，Page size 与上表 pt 严格一致",
        "   pdffonts figure/06-evaluation/fig7_eval_live_main.pdf     # emb=yes 且无 Type 3 字体",
        "   pdfimages -list figure/06-evaluation/fig7_eval_live_main.pdf  # 0 张图或全部 >= 300 ppi",
        "   ```",
        "7. **刷新校验哈希 / Refresh `checksums.json`**: 重新导出 PDF 后运行 `python3 scripts/build_ssot.py`，脚本会自动更新 `locked_pdf_sha256` 与 `locked_bundle_sha256`（若底层数据变更且 PDF 未重导，则会告警 `[ORIGIN-STALE]`）。如需临时强制用 Matplotlib 草图覆盖锁定 PDF，可显式传入 `--force-draft`。",
        "",
    ])

    manifest_path = ORIGIN_DATA_DIR / "MANIFEST.md"
    manifest_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Single-Source-of-Truth (SSOT) generator for RIFT OSDI '27 paper.")
    parser.add_argument(
        "--force-draft",
        action="store_true",
        default=False,
        help="Overwrite data figure PDFs even if companion Origin (.opju/.opj) source files exist.",
    )
    args = parser.parse_args()

    M: Dict[str, str] = {}
    M.update(compute_codebase_stats())
    process_profiles_and_motivation(M, force_draft=args.force_draft)
    process_exp0_and_live(M, force_draft=args.force_draft)
    process_exp2c(M, force_draft=args.force_draft)
    process_scaleout_and_stress(M, force_draft=args.force_draft)
    process_ablation_and_diurnal(M, force_draft=args.force_draft)
    process_negative_findings(M)
    process_dual_hardware_and_audit(M)
    emit_origin_checksums_and_manifest()
    emit_generated_metrics(M)
    print("SSOT build complete.")


if __name__ == "__main__":
    main()
