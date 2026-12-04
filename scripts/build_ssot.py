#!/usr/bin/env python3
"""Single-Source-of-Truth (SSOT) generator for RIFT OSDI '27 paper.

Reads strictly read-only from:
  - /data/rift-results/osdi27_v3/ (primary v3 profiles, exp0, exp1*, exp2c, exp6_scaleout*,
    gate_live_3pt, live Stage 1 exp2_aligned_rate_scale, and live Stages 2-7 with transparent
    des_preview fallback when live stages are pending)
  - /data/rift-results/osdi27/{exp7_live_l2_tp_bench_{14b,30b_fp8}.json,E_temporal_window.csv,F_l2_tp_scale.csv,G_mismatch_25pct.csv} (Sec. 7 negative findings)
  - /root/RIFT (git SHA and exact core LOC counts)

Emits:
  1. /root/RIFT-Writing/generated/generated_metrics.tex
  2. 6 publication-grade 1:1 vector PDF data figures (fig3, fig4, fig7, fig8, fig9, fig10)
     + reproducible summary CSVs under figure/{03-motivation,06-evaluation}/origin/data/
  3. /root/RIFT-Writing/WRITING_STATUS.md
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
FIG_MOT = ROOT_DIR / "figure/03-motivation"
FIG_EVAL = ROOT_DIR / "figure/06-evaluation"
CSV_MOT = FIG_MOT / "origin/data"
CSV_EVAL = FIG_EVAL / "origin/data"

for d in [GEN_DIR, FIG_MOT, FIG_EVAL, CSV_MOT, CSV_EVAL]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Embedded TrueType Arial Typography (OSDI '27 Spec: 7.0-8.0pt Arial, Type 42)
# ---------------------------------------------------------------------------
for ff in [ROOT_DIR / "arial.ttf", ROOT_DIR / "arialbd.ttf"]:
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
    """Format numeric label with true Unicode minus sign for negative values."""
    s = f"{abs(val):{fmt}}{suffix}"
    return f"\u2212{s}" if val < 0 else s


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
def process_profiles_and_motivation(M: Dict[str, str]):
    prof_rows = {}
    idle_2520s, idle_caps, l1_pows, freq_sws = [], [], [], []
    ttft_mapes, tpot_mapes, energy_mapes, mix_e_mapes, pd_e_mapes = [], [], [], [], []
    kv_t_mapes, kv_e_mapes = [], []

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
        kv_t_mapes.append(float(p_val["kv_time_mape_pct"]))
        kv_e_mapes.append(float(p_val["kv_energy_mape_pct"]))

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
    M["MapeKvTimeRange"] = f"{min(kv_t_mapes):.2f}--{max(kv_t_mapes):.2f}"
    M["MapeKvEnergyRange"] = f"{min(kv_e_mapes):.2f}--{max(kv_e_mapes):.2f}"
    M["MlaVsGqaRatio"] = f"{prof_rows['Llama-3.1-8B-Instruct'][0]['kv_bytes_per_token'] / prof_rows['DeepSeek-V2-Lite-Chat'][0]['kv_bytes_per_token']:.1f}"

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
    else:
        M["PtwoPDirectPixGbps"] = "0.00"
        M["PtwoPDirectNodeGbps"] = "0.00"
        M["PtwoPDirectSysGbps"] = "0.00"
        M["PtwoPDirectAggGbps"] = "0.00"

    # --- Fig. 3: Hardware DVFS Curves & Mixed Co-Location / Clock-Coupling Tax ---
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 1.98))
    fig.subplots_adjust(left=0.070, right=0.985, top=0.775, bottom=0.285, wspace=0.34)

    rows_3a = []
    series_cfg = [
        ("Llama-3.1-8B-Instruct", "Llama-8B",  "#1B4F72", "#5499C7", "o", "^"),
        ("Qwen3-30B-A3B-FP8",     "Qwen3-30B", "#16A085", "#D68910", "D", "s"),
    ]
    freqs_ref = llama_pf_norm = llama_dc_norm = None

    for mod, short, c_pf, c_dc, m_pf, m_dc in series_cfg:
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
        pf_norm = pf_ms / pf_ms[-1]
        dc_norm = dc_ms / dc_ms[-1]

        ax_a.plot(freqs, pf_w, color=c_pf, marker=m_pf, markersize=3.1, lw=1.55, ls="-",
                  label=f"{short} Prefill (W)", zorder=5)
        ax_a.plot(freqs, dc_w, color=c_dc, marker=m_dc, markersize=3.1, lw=1.45, ls="--",
                  label=f"{short} Decode (W)", zorder=5)

        if mod == "Llama-3.1-8B-Instruct":
            freqs_ref, llama_pf_norm, llama_dc_norm = freqs, pf_norm, dc_norm
            # Emit exact Llama-8B L=3072 & B=16 C=1024 DVFS macros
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

    pd.DataFrame(rows_3a).to_csv(CSV_MOT / "fig3a_power_latency_tiers.csv", index=False)

    # Idle & L1 baselines (placed cleanly below horizontal lines & well clear of purple Decode Lat. curve)
    idle_mean = float(np.mean(idle_2520s))
    l1_mean = float(np.mean(l1_pows))
    ax_a.axhline(idle_mean, color="#7F8C8D", ls="-.", lw=0.85, zorder=2.5)
    ax_a.axhline(l1_mean, color="#2C3E50", ls=":", lw=1.0, zorder=2.5)
    ax_a.text(1920, 56.0, f"Idle ({min(idle_2520s):.1f}\u2013{max(idle_2520s):.1f} W)",
              fontsize=6.2, color="#4D5656", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.92), zorder=7)
    ax_a.text(1920, 10.5, f"L1 Parked ({min(l1_pows):.1f}\u2013{max(l1_pows):.1f} W)",
              fontsize=6.2, color="#2C3E50", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.02", fc="white", ec="none", alpha=0.92), zorder=7)
    ax_a.axvspan(1200, 2520, color="#EBF3FA", alpha=0.50, zorder=1)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color("#8B2635")
    ax_a2.spines["right"].set_linewidth(0.65)
    ax_a2.plot(freqs_ref, llama_pf_norm, color="#C0392B", ls=":", lw=1.25, marker="x", markersize=3.0,
               label="Prefill Lat. (\u00d7)", zorder=4)
    ax_a2.plot(freqs_ref, llama_dc_norm, color="#8E44AD", ls="-.", lw=1.25, marker="+", markersize=3.5,
               label="Decode Lat. (\u00d7)", zorder=4)
    ax_a2.set_ylabel("Norm. Lat. (\u00d7 vs. 2.52 GHz)", color="#7B241C", labelpad=2.5)
    ax_a2.tick_params(axis="y", colors="#7B241C", pad=2)
    ax_a2.set_ylim(0.00, 4.05)
    ax_a2.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax_a2.set_yticklabels(["1\u00d7", "2\u00d7", "3\u00d7", "4\u00d7"])

    # Drop vertical arrow cleanly at x=1200 in open white space above all prefill/decode curves
    ax_a.annotate(
        f"2520\u21921200 MHz:\nDecode \u2212{M['MotLlamaDcPowDrop']}% W, +{M['MotLlamaDcLatUp']}% lat",
        xy=(1200, float(M["MotLlamaDcPowLo"]) + 4.0), xytext=(1260, 344),
        ha="center", va="center", fontsize=6.2, color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#A9CCE3", lw=0.6, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.85, connectionstyle="arc3,rad=0.0"),
        zorder=8,
    )

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xlabel("GPU SM Clock Frequency (MHz)", labelpad=2.5)
    ax_a.set_ylabel("Measured GPU Power (W)", labelpad=2.5)
    ax_a.set_xlim(540, 2600)
    ax_a.set_ylim(-14, 412)
    ax_a.set_xticks([600, 900, 1200, 1500, 1800, 2100, 2520])
    ax_a.set_yticks([0, 100, 200, 300, 400])
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 1.01),
                ncol=3, frameon=False, fontsize=6.1, handlelength=1.35, handletextpad=0.3, columnspacing=0.45)

    # Panel (b): Decomposed Mixed Co-Location / Clock-Coupling Tax & Aligned Decode Power Drop
    rows_3b = []
    for mod in ["Llama-3.1-8B-Instruct", "Qwen2.5-14B-Instruct", "Qwen3-30B-A3B-FP8", "DeepSeek-V2-Lite-Chat"]:
        prof, raw, _ = prof_rows[mod]
        dc = pd.DataFrame(raw["decode_samples"] + raw.get("decode_holdout", []))
        d16 = dc[(dc["batch_size"] == 16) & (dc["context_tokens"] == 1024)].drop_duplicates("freq_mhz").set_index("freq_mhz")
        # Aligned with Fig. 3(a) & Sec. 3.1: power drop from 2,520 -> 1,200 MHz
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
    df3b.to_csv(CSV_MOT / "fig3b_clock_coupling_tax.csv", index=False)
    # Compute decode power drop range across ALL 4 profiled models (matches Fig. 3(b) identically!)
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
    M["TaxDsFourKColoc"] = f"{ds4_col:.2f}"
    M["TaxDsFourKClk"] = f"{ds4_clk:.2f}"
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
    # Strict (L=4,096, K=128) range across the 3 TP=1 models vs. long cold prompts L in {4,096, 8,192}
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

    x = np.arange(len(df3b))
    w = 0.27
    # Stacked bars honestly decompose Co-location Interference (base) + SM Clock Mismatch (crimson cap)
    ax_b.bar(x - w, df3b["mean_coloc_pct"], width=w, color="#1B4F72", edgecolor="#222222", lw=0.48,
             label="Mean Interf. (% $E_{\\mathrm{mix}}$)", zorder=4)
    ax_b.bar(x - w, df3b["mean_clk_pct"], bottom=df3b["mean_coloc_pct"], width=w, color="#C0392B",
             edgecolor="#222222", lw=0.45, label="SM Clock Mismatch", zorder=5)
    ax_b.bar(x, df3b["max_coloc_pct"], width=w, color="#D68910", hatch="\\\\", edgecolor="#222222", lw=0.48,
             label="Peak Interf. (% $E_{\\mathrm{mix}}$)", zorder=4)
    ax_b.bar(x, df3b["max_clk_pct"], bottom=df3b["max_coloc_pct"], width=w, color="#C0392B",
             edgecolor="#222222", lw=0.45, zorder=5)
    b3 = ax_b.bar(x + w, df3b["decode_drop_pct"], width=w, color="#5499C7", hatch="//", edgecolor="#222222", lw=0.48,
                  label="Dec. Drop (2520\u21921200)", zorder=4)

    for xi in range(len(df3b)):
        hm = float(df3b.loc[xi, "mean_tax_pct"])
        hp = float(df3b.loc[xi, "max_tax_pct"])
        hd = float(df3b.loc[xi, "decode_drop_pct"])
        if hm >= 0.5:
            ax_b.text(xi - w, hm + 1.0, f"{hm:.1f}", ha="center", va="bottom", fontsize=6.2, color="#111111")
        if hp >= 0.5:
            dx_p = -0.04 if xi == 0 else 0.0
            ax_b.text(xi + dx_p, hp + 1.0, f"{hp:.1f}", ha="center", va="bottom", fontsize=6.2, color="#111111")
        dx_d = +0.04 if xi == 0 else 0.0
        ax_b.text(xi + w + dx_d, hd + 1.0, f"{hd:.1f}", ha="center", va="bottom", fontsize=6.2, color="#111111")
    # Annotate Qwen-14B TP2 note: M infeasible for L>=512
    ax_b.text(1 - w * 0.5, 4.5, "M infeas.\nL\u2265512", ha="center", va="bottom",
              fontsize=6.2, color="#922B21", fontweight="bold")

    ax_b.axvline(1.5, color="#7F8C8D", ls="--", lw=0.85, zorder=3)
    ax_b.text(0.5, 69.2, "Dense GQA", ha="center", va="top", fontsize=6.3, fontweight="bold", color="#2C3E50",
              bbox=dict(boxstyle="round,pad=0.14", fc="#F4F6F7", ec="none"))
    ax_b.text(2.5, 69.2, "Sparse MoE", ha="center", va="top", fontsize=6.3, fontweight="bold", color="#7B241C",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FDEDEC", ec="none"))

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xlabel("Model Architecture (8\u00d7L20 Profiled)", labelpad=2.0)
    ax_b.set_ylabel("Tax (% $E_{\\mathrm{mix}}$) / Dec. Drop (%)", labelpad=2.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(df3b["short"], fontsize=6.5)
    ax_b.set_ylim(0, 72.0)
    ax_b.set_yticks([0, 15, 30, 45, 60])
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
                fontsize=6.1, handlelength=1.2, handletextpad=0.30, columnspacing=0.55)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Prefill vs. Decode Power-Latency (9 Clock Tiers)"),
        (ax_b, "(b) Mixed Co-Location / Clock Tax & Decode Drop"),
    ], y_fig=0.015)

    fig.savefig(FIG_MOT / "fig3_clock_coupling_power.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)

    # --- Fig. 4: 2D (L, K) Crossover (C2 >0 Sentinel Safe!) & Interconnect Exp1b ---
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 1.98))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.795, bottom=0.285, wspace=0.35)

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

    # Panel (a): Qwen3-30B-A3B-FP8 2D (L, K) heatmap, guarding BOTH -1.0 and NaN sentinels!
    d0 = q30[q30["dvfs_enabled"] == True].copy()
    d6 = q36[q36["dvfs_enabled"] == True].copy()
    Ls = sorted(d0["input_tokens"].unique())
    Ks = sorted(d0["output_tokens"].unique())

    Z0 = np.full((len(Ks), len(Ls)), np.nan)
    Z0_bin = np.full((len(Ks), len(Ls)), np.nan)  # >0 if PD wins (energy or M-infeas), <0 if M wins, NaN if neither
    Z6_bin = np.full((len(Ks), len(Ls)), np.nan)
    m_infeas_mask = np.zeros((len(Ks), len(Ls)), dtype=bool)
    p_infeas_mask = np.zeros((len(Ks), len(Ls)), dtype=bool)
    neither_mask = np.zeros((len(Ks), len(Ls)), dtype=bool)

    for r_i, K in enumerate(Ks):
        for c_i, L in enumerate(Ls):
            row0 = d0[(d0["input_tokens"] == L) & (d0["output_tokens"] == K)].iloc[0]
            me0, pe0 = float(row0["mixed_energy_j"]), float(row0["pd_energy_j"])
            m0_ok = np.isfinite(me0) and (me0 > 0.0)
            p0_ok = np.isfinite(pe0) and (pe0 > 0.0)
            if m0_ok and p0_ok:
                adv = (me0 - pe0) / me0 * 100.0
                Z0[r_i, c_i] = adv
                Z0_bin[r_i, c_i] = adv
            elif (not m0_ok) and p0_ok:
                m_infeas_mask[r_i, c_i] = True
                Z0[r_i, c_i] = 32.0  # visual saturated blue + hatched overlay
                Z0_bin[r_i, c_i] = 32.0
            elif m0_ok and (not p0_ok):
                p_infeas_mask[r_i, c_i] = True
                Z0[r_i, c_i] = -25.0
                Z0_bin[r_i, c_i] = -25.0
            else:
                neither_mask[r_i, c_i] = True
                Z0[r_i, c_i] = np.nan
                Z0_bin[r_i, c_i] = np.nan

            row6 = d6[(d6["input_tokens"] == L) & (d6["output_tokens"] == K)].iloc[0]
            me6, pe6 = float(row6["mixed_energy_j"]), float(row6["pd_energy_j"])
            m6_ok = np.isfinite(me6) and (me6 > 0.0)
            p6_ok = np.isfinite(pe6) and (pe6 > 0.0)
            if m6_ok and p6_ok:
                Z6_bin[r_i, c_i] = (me6 - pe6) / me6 * 100.0
            elif (not m6_ok) and p6_ok:
                Z6_bin[r_i, c_i] = 32.0
            elif m6_ok and (not p6_ok):
                Z6_bin[r_i, c_i] = -25.0
            else:
                Z6_bin[r_i, c_i] = np.nan

    cmap = LinearSegmentedColormap.from_list("rift_div", ["#C0392B", "#E8A87C", "#FFFFFF", "#85C1E9", "#1B4F72"], N=256)
    im = ax_a.imshow(Z0, origin="lower", aspect="auto", cmap=cmap, vmin=-25.0, vmax=35.0, interpolation="nearest", zorder=1)

    for r_i in range(len(Ks)):
        for c_i in range(len(Ls)):
            if m_infeas_mask[r_i, c_i]:
                ax_a.add_patch(Rectangle((c_i - 0.5, r_i - 0.5), 1.0, 1.0,
                                         facecolor="#154360", edgecolor="#FFFFFF", hatch="///", lw=0.4, zorder=2))
                ax_a.text(c_i, r_i, "PD*", ha="center", va="center", fontsize=6.1, fontweight="bold", color="white",
                          path_effects=[pe.withStroke(linewidth=1.4, foreground="#154360")], zorder=7)
            elif p_infeas_mask[r_i, c_i]:
                ax_a.add_patch(Rectangle((c_i - 0.5, r_i - 0.5), 1.0, 1.0,
                                         facecolor="#922B21", edgecolor="#FFFFFF", hatch="\\\\\\", lw=0.4, zorder=2))
                ax_a.text(c_i, r_i, "M*", ha="center", va="center", fontsize=6.1, fontweight="bold", color="white",
                          path_effects=[pe.withStroke(linewidth=1.4, foreground="#922B21")], zorder=7)
            elif neither_mask[r_i, c_i] or not np.isfinite(Z0[r_i, c_i]):
                ax_a.add_patch(Rectangle((c_i - 0.5, r_i - 0.5), 1.0, 1.0,
                                         facecolor="#BFC9CA", edgecolor="#FFFFFF", hatch="..", lw=0.4, zorder=2))
                ax_a.text(c_i, r_i, "Inf.", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#333333",
                          zorder=7)
            else:
                val = Z0[r_i, c_i]
                vi = int(round(val))
                lbl = "0" if vi == 0 else f"{vi:+d}"
                is_dark = (val > 16.0 or val < -14.0)
                txt_col = "white" if is_dark else "#111111"
                norm_v = float(np.clip((val - (-25.0)) / (35.0 - (-25.0)), 0.0, 1.0))
                cell_fc = cmap(norm_v)
                # Keep contour-adjacent labels (+14 at (0,3), +16 at (0,4), +11 at (1,4), 0 at (2,3), +4 at (2,4), +2 at (3,4)) strictly clear of both contours & arrow
                x_pos = c_i
                y_pos = r_i
                if r_i == 0 and c_i == 3:
                    y_pos = r_i - 0.24
                elif r_i == 0 and c_i == 4:
                    x_pos = c_i + 0.16
                elif r_i == 1 and c_i == 4:
                    # Shift LEFTWARD into open cell center-left, well clear of red APC 60% contour on right edge!
                    x_pos = c_i - 0.14
                    y_pos = r_i - 0.12
                elif r_i == 2 and c_i == 3:
                    x_pos = c_i - 0.21
                elif r_i == 2 and c_i == 4:
                    x_pos = c_i - 0.06
                    y_pos = r_i + 0.14
                elif r_i == 3 and c_i == 4:
                    x_pos = c_i - 0.18
                ax_a.text(x_pos, y_pos, lbl, ha="center", va="center", fontsize=6.2, fontweight="bold" if abs(vi) <= 3 else "normal",
                          color=txt_col,
                          path_effects=[pe.withStroke(linewidth=1.5, foreground=cell_fc)],
                          bbox=dict(boxstyle="round,pad=0.08", fc=cell_fc, ec="none", alpha=1.0),
                          zorder=7)

    Xg, Yg = np.meshgrid(np.arange(len(Ls)), np.arange(len(Ks)))
    ax_a.contour(Xg, Yg, Z0_bin, levels=[0.0], colors=["#111111"], linewidths=[1.45], linestyles=["-"], zorder=4)
    ax_a.contour(Xg, Yg, Z6_bin, levels=[0.0], colors=["#C0392B"], linewidths=[1.45], linestyles=["--"], zorder=5)

    # Place APC->M badge cleanly centered in the open corridor between K=128 and K=512 (zero overlap on +4!)
    ax_a.annotate("", xy=(4.24, 1.38), xytext=(2.98, 1.38),
                  arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2), zorder=8)
    ax_a.text(3.58, 1.65, "APC\u2192M", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#922B21",
              bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="#E6B0AA", lw=0.5, alpha=0.96), zorder=8)
    ax_a.text(1.00, 2.52, "M wins", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#78281F",
              bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="#E6B0AA", lw=0.45, alpha=0.95), zorder=8)
    ax_a.text(5.50, 0.50, "PD wins", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#154360",
              bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="#A9CCE3", lw=0.45, alpha=0.95), zorder=8)

    ax_a.set_xticks(np.arange(len(Ls)))
    ax_a.set_xticklabels(["64", "128", "256", "512", "1k", "2k", "4k", "8k"])
    ax_a.set_yticks(np.arange(len(Ks)))
    ax_a.set_yticklabels(["32", "128", "512", "1.5k"])
    ax_a.set_xlabel("Prompt Length L (tokens)", labelpad=2.5)
    ax_a.set_ylabel("Output Length K (tokens)", labelpad=2.5)
    ax_a.spines["top"].set_visible(True)
    ax_a.spines["right"].set_visible(True)

    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x1 + 0.008, pos_a.y0, 0.011, pos_a.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("PD Adv. (%)", fontsize=6.3, labelpad=2)
    cb.ax.tick_params(labelsize=6.2, length=2.0, pad=1.5)
    cb.set_ticks([-20, 0, 15, 30])

    h_a = [
        Line2D([0], [0], color="#111111", lw=1.5, ls="-",  label=f"APC 0% ({q30_pe+q30_pi}/32)"),
        Line2D([0], [0], color="#C0392B", lw=1.5, ls="--", label=f"APC 60% ({q36_pe+q36_pi}/32)"),
        Patch(facecolor="#154360", hatch="///", edgecolor="#FFFFFF", lw=0.45, label="PD* (M-Inf.)"),
    ]
    ax_a.legend(handles=h_a, loc="lower center", bbox_to_anchor=(0.50, 1.01),
                ncol=3, frameon=False, fontsize=6.0, handlelength=1.20, handletextpad=0.25, columnspacing=0.40)

    # Panel (b): Interconnect Sensitivity (exp1b, APC=50%, 12 vs 900 GB/s NVLink 4) — C2 exhaustive 4-way partition!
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

    df4b = pd.DataFrame(rows_4b)
    df4b.to_csv(CSV_MOT / "fig4b_interconnect_breakdown.csv", index=False)
    has_both_infeas = bool((df4b["both_infeas"] > 0).any())

    x = np.arange(len(models_4b))
    w = 0.34
    for bi, (bw, dx) in enumerate([(12.0, -w/2 - 0.02), (900.0, +w/2 + 0.02)]):
        sub = df4b[df4b["bw"] == bw].set_index("model").loc[models_4b]
        m_v = sub["m_win"].values
        pe_v = sub["pd_e"].values
        pi_v = sub["pd_inf"].values
        bi_v = sub["both_infeas"].values
        ax_b.bar(x + dx, m_v, width=w, color="#D68910", hatch="",
                 edgecolor="#222222", lw=0.45, zorder=4)
        ax_b.bar(x + dx, pe_v, width=w, bottom=m_v, color="#1B4F72", hatch="",
                 edgecolor="#222222", lw=0.45, zorder=4)
        ax_b.bar(x + dx, pi_v, width=w, bottom=m_v + pe_v, color="#5499C7", hatch="xx",
                 edgecolor="#222222", lw=0.45, zorder=4)
        if has_both_infeas:
            ax_b.bar(x + dx, bi_v, width=w, bottom=m_v + pe_v + pi_v, color="#BFC9CA", hatch="..",
                     edgecolor="#222222", lw=0.45, zorder=4)
        for xi in range(len(models_4b)):
            ax_b.text(xi + dx, m_v[xi] / 2.0, f"{int(m_v[xi])}", ha="center", va="center",
                      fontsize=6.3, fontweight="bold", color="#111111",
                      path_effects=[pe.withStroke(linewidth=2.4, foreground="#D68910")], zorder=6)
            ax_b.text(xi + dx, 32.8, "12" if bi == 0 else "900", ha="center", va="bottom",
                      fontsize=6.2, color="#444444", zorder=6)

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xlabel("Model (APC=50%; Left: 12 GB/s, Right: 900 GB/s)", labelpad=2.5)
    ax_b.set_ylabel("Grid Cells (out of 32)", labelpad=2.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([MODEL_SHORT[m] for m in models_4b], fontsize=6.5)
    ax_b.set_ylim(0, 39.5)
    ax_b.set_yticks([0, 8, 16, 24, 32])

    h_b = [
        Patch(facecolor="#D68910", edgecolor="#222222", lw=0.45, label="Mixed Wins"),
        Patch(facecolor="#1B4F72", edgecolor="#222222", lw=0.45, label="PD Wins (Energy)"),
        Patch(facecolor="#5499C7", hatch="xx", edgecolor="#222222", lw=0.45, label="PD (M-Infeas.)"),
    ]
    if has_both_infeas:
        h_b.append(Patch(facecolor="#BFC9CA", hatch="..", edgecolor="#222222", lw=0.45, label="Both Infeas."))
    ax_b.legend(handles=h_b, loc="lower center", bbox_to_anchor=(0.48, 1.01),
                ncol=len(h_b), frameon=False, fontsize=6.0 if has_both_infeas else 6.1,
                handlelength=1.15, handletextpad=0.28, columnspacing=0.45 if has_both_infeas else 0.50)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) 2D Crossover (Qwen3-30B; PD* = Mixed Infeasible)"),
        (ax_b, "(b) Interconnect Sweep (12 vs. 900 GB/s, APC=50%)"),
    ], y_fig=0.015)

    fig.savefig(FIG_MOT / "fig4_crossover_apc.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)

    # Upgrade §3 Motivation figures & macros to the clean 2-Figure, 4-Panel OSDI layout
    _build_osdi_motivation_figures_and_macros(M)


def _build_osdi_motivation_figures_and_macros(M: Dict[str, str]) -> None:
    """Emit OSDI-style problem-only §3 Motivation figures (2 Figures, 4 Panels) and SSOT macros:
      - Fig. 3 (fig3_clock_coupling_power.pdf, 7.000 x 2.38 in):
          (a) Live L20 V-f normalized J/token curves: Dense (Llama-8B) vs. MoE (Qwen3-30B) [MHz]
          (b) Live cross-generation V-f shift on Llama-3.1-8B: L20 PCIe vs. A800 SXM4 [% of f_max]
      - Fig. 4 (fig4_crossover_apc.pdf, 7.000 x 2.75 in):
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
    pd.DataFrame(vf_rows).to_csv(CSV_MOT / "fig3_vf_curves.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.000, 1.94), gridspec_kw={"wspace": 0.22})
    ax1.axhline(1.0, color=c_gray, linestyle=":", linewidth=0.85)
    ax1.plot(f_l20_l, pn_l20_l, color=c_blue, ls="-", marker="o", ms=2.8, lw=1.35, label="Llama-8B (Dense) Prefill")
    ax1.plot(f_l20_l, dn_l20_l, color=c_blue, ls="--", marker="s", ms=2.6, lw=1.35, label="Llama-8B (Dense) Decode")
    ax1.plot(f_l20_q, pn_l20_q, color=c_orange, ls="-", marker="^", ms=3.0, lw=1.35, label="Qwen3-30B (MoE) Prefill")
    ax1.plot(f_l20_q, dn_l20_q, color=c_orange, ls="--", marker="D", ms=2.5, lw=1.35, label="Qwen3-30B (MoE) Decode")
    for fs, ys, col in ((f_l20_l, pn_l20_l, c_blue), (f_l20_l, dn_l20_l, c_blue),
                        (f_l20_q, pn_l20_q, c_orange), (f_l20_q, dn_l20_q, c_orange)):
        bi = int(np.argmin(ys))
        ax1.scatter([fs[bi]], [ys[bi]], marker="*", s=62, color=col, edgecolor="black", linewidth=0.50, zorder=6)

    ax1.annotate(
        f"Dense D: 1.5k (-{M['MotVFLlamaDcSave']}%)",
        xy=(1500, dn_l20_l[f_l20_l.index(1500)]), xytext=(1050, 0.65),
        arrowprops=dict(arrowstyle="->", color=c_blue, lw=0.80),
        fontsize=5.6, color=c_blue, fontweight="bold", ha="center",
    )
    ax1.annotate(
        "P & MoE: 2.1k",
        xy=(2100, pn_l20_q[f_l20_q.index(2100)]), xytext=(2135, 0.65),
        arrowprops=dict(arrowstyle="->", color=c_orange, lw=0.80),
        fontsize=5.6, color=c_orange, fontweight="bold", ha="center",
    )
    style_axes(ax1, grid_axis="both")
    ax1.set_xlabel("L20 SM Clock Frequency (MHz; $\\star$ = Optimum)", fontsize=6.8, labelpad=1.8)
    ax1.set_ylabel("Norm. J / Token (vs. $f_{\\max}$)", fontsize=6.8, labelpad=2.2)
    ax1.set_xlim(520, 2620)
    ax1.set_xticks([600, 900, 1200, 1500, 1800, 2100, 2520])
    ax1.set_xticklabels(["600", "900", "1.2k", "1.5k", "1.8k", "2.1k", "2.52k"], fontsize=6.2)
    ax1.set_ylim(0.58, 1.48)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.5, handlelength=1.6, borderpad=0.28, labelspacing=0.22)

    ax2.axhline(1.0, color=c_gray, linestyle=":", linewidth=0.85)
    x_l20 = [100.0 * f / f_l20_l[-1] for f in f_l20_l]
    x_a800 = [100.0 * f / f_a800_l[-1] for f in f_a800_l]
    ax2.plot(x_l20, pn_l20_l, color=c_blue, ls="-", marker="o", ms=2.8, lw=1.35, label="L20 PCIe (2.52 GHz) Prefill")
    ax2.plot(x_l20, dn_l20_l, color=c_blue, ls="--", marker="s", ms=2.6, lw=1.35, label="L20 PCIe (2.52 GHz) Decode")
    ax2.plot(x_a800, pn_a800_l, color=c_green, ls="-", marker="^", ms=3.0, lw=1.35, label="A800 SXM4 (1.41 GHz) Prefill")
    ax2.plot(x_a800, dn_a800_l, color=c_green, ls="--", marker="D", ms=2.5, lw=1.35, label="A800 SXM4 (1.41 GHz) Decode")
    for xs, ys, col in ((x_l20, pn_l20_l, c_blue), (x_l20, dn_l20_l, c_blue),
                        (x_a800, pn_a800_l, c_green), (x_a800, dn_a800_l, c_green)):
        bi = int(np.argmin(ys))
        ax2.scatter([xs[bi]], [ys[bi]], marker="*", s=62, color=col, edgecolor="black", linewidth=0.50, zorder=6)

    a_db, a_pb = int(np.argmin(dn_a800_l)), int(np.argmin(pn_a800_l))
    ax2.annotate(
        f"A800 D: {f_a800_l[a_db]} MHz (-{M['MotVFAEightDcSave']}%)",
        xy=(x_a800[a_db], dn_a800_l[a_db]), xytext=(38.0, 0.635),
        arrowprops=dict(arrowstyle="->", color=c_green, lw=0.80),
        fontsize=5.5, color=c_green, fontweight="bold", ha="center",
    )
    ax2.annotate(
        f"A800 P: {f_a800_l[a_pb]:,} MHz (-{M['MotVFAEightPfSave']}%)",
        xy=(x_a800[a_pb], pn_a800_l[a_pb]), xytext=(83.5, 0.635),
        arrowprops=dict(arrowstyle="->", color=c_green, lw=0.80),
        fontsize=5.5, color=c_green, fontweight="bold", ha="center",
    )
    style_axes(ax2, grid_axis="both")
    ax2.set_xlabel("SM Clock (% of $f_{\\max}$; $\\star$ = Optimum)", fontsize=6.8, labelpad=1.8)
    ax2.set_ylabel("Norm. J / Token (vs. $f_{\\max}$)", fontsize=6.8, labelpad=2.2)
    ax2.set_xlim(12, 104)
    ax2.set_xticks([20, 40, 60, 80, 100])
    ax2.set_ylim(0.58, 1.48)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.5, handlelength=1.6, borderpad=0.28, labelspacing=0.22)

    fig.subplots_adjust(left=0.072, right=0.988, top=0.945, bottom=0.305)
    p1, p2 = ax1.get_position(), ax2.get_position()
    fig.text(0.5 * (p1.x0 + p1.x1), 0.02, "(a) Phase & Architecture Split on Live L20 (Dense vs. MoE)",
             ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")
    fig.text(0.5 * (p2.x0 + p2.x1), 0.02, "(b) Cross-Generation Shift on Llama-3.1-8B (L20 vs. A800)",
             ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")
    fig.savefig(FIG_MOT / "fig3_clock_coupling_power.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)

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
        pd_cnt = pd_e_cnt = m_cnt = both_inf = 0
        max_m_win = 0.0
        for r in rows:
            ii = k_idx[int(r["output_tokens"])]
            jj = l_idx[int(r["input_tokens"])]
            me = float(r["mixed_energy_j"])
            pe = float(r["pd_energy_j"])
            m_ok = _math.isfinite(me) and me > 0.0
            p_ok = _math.isfinite(pe) and pe > 0.0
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
        return ls, ks, sav, inf_m, stats, rows

    fig = plt.figure(figsize=(7.000, 1.98))
    outer = _gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.25)
    sub_a = _gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.11)

    hm_specs = [
        ("L20 PCIe\nHit = 0%", "LTwentyLlamaZero", art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.0.csv"),
        ("L20 PCIe\nHit = 50%", "LTwentyLlamaFifty", art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.50.csv"),
        ("A800 NV8\nHit = 50%", "AEightLlamaFifty", art_a800 / "crossover" / "a800_exp1_crossover_Llama-3.1-8B-Instruct_apc0.50.csv"),
    ]
    im_last = None
    ax_a_list = []
    aligned_rows = []
    for idx, (title, mtag, path) in enumerate(hm_specs):
        ax = fig.add_subplot(sub_a[0, idx])
        ax_a_list.append(ax)
        ls, ks, sav, inf_m, st, _ = _load_xover_grid(path)
        M[f"MotX{mtag}Pd"] = str(st["pd"])
        M[f"MotX{mtag}PdE"] = str(st["pd_e"])
        M[f"MotX{mtag}MInf"] = str(st["m_inf"])
        M[f"MotX{mtag}M"] = str(st["m"])
        M[f"MotX{mtag}PdPct"] = f"{st['pd_pct']:.1f}"
        M[f"MotX{mtag}MPct"] = f"{st['m_pct']:.1f}"
        M[f"MotX{mtag}MaxMWin"] = f"{st['max_m_win']:.1f}"
        aligned_rows.append({"tag": mtag, **st})

        im_last = ax.imshow(sav, origin="lower", aspect="auto", cmap="RdBu", vmin=-20.0, vmax=20.0)
        for ii in range(len(ks)):
            for jj in range(len(ls)):
                if inf_m[ii, jj]:
                    ax.text(jj, ii, "\u00d7", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
        ax.set_title(f"{title}\n(PD: {st['pd']}/{st['tot']})", fontsize=6.7, pad=3.0)
        ax.set_xticks(range(0, len(ls), 2))
        ax.set_xticklabels(
            [str(ls[i]) if ls[i] < 1024 else f"{ls[i] // 1024}k" for i in range(0, len(ls), 2)],
            rotation=40, fontsize=6.0,
        )
        if idx == 0:
            ax.set_yticks(range(len(ks)))
            ax.set_yticklabels([str(k) for k in ks], fontsize=6.2)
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
            _, _, _, _, st, _ = _load_xover_grid(path)
            M[f"MotX{mtag}Pd"] = str(st["pd"])
            M[f"MotX{mtag}M"] = str(st["m"])
            M[f"MotX{mtag}PdPct"] = f"{st['pd_pct']:.1f}"
            M[f"MotX{mtag}MPct"] = f"{st['m_pct']:.1f}"
            M[f"MotX{mtag}MaxMWin"] = f"{st['max_m_win']:.1f}"
            aligned_rows.append({"tag": mtag, **st})
    pd.DataFrame(aligned_rows).to_csv(CSV_MOT / "fig4a_crossover_aligned.csv", index=False)

    # Plain-English physical mechanism macros at (L=4,096, K=1,536)
    def _mech(path: Path, pref: str):
        rows = list(_csv.DictReader(path.open("r", encoding="utf-8", newline="")))
        r = next(x for x in rows if str(x["dvfs_enabled"]).lower() == "true"
                 and int(x["input_tokens"]) == 4096 and int(x["output_tokens"]) == 1536)
        M[f"{pref}ColocJ"] = f"{float(r['colocation_interference_tax_j']):.1f}"
        M[f"{pref}ClkJ"] = f"{float(r['true_clock_coupling_tax_j']):.1f}"
        M[f"{pref}KvJ"] = f"{float(r['kv_transfer_tax_j']):.1f}"
        return float(r["kv_transfer_tax_j"])

    kv_js = [
        _mech(art_l20 / "crossover" / "exp1_crossover_Llama-3.1-8B-Instruct_apc0.0.csv", "MotMechLTwentyLlama"),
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
    nd_norm, fd_norm, nd_slo, fd_slo, c_labels, clus_rows = [], [], [], [], [], []
    for cid, lbl, mtag in order:
        sm = by_cell[cid]
        v_j = float(sm["vllm"]["j_per_good_token"])
        nd_j, fd_j = float(sm["nodg_dvfs"]["j_per_good_token"]), float(sm["fudg_dvfs"]["j_per_good_token"])
        nd_s, fd_s = float(sm["nodg_dvfs"]["slo_attainment_pct"]), float(sm["fudg_dvfs"]["slo_attainment_pct"])
        nd_p, fd_p = float(sm["nodg_dvfs"]["mean_power_w"]), float(sm["fudg_dvfs"]["mean_power_w"])
        c_labels.append(lbl)
        nd_norm.append(nd_j / v_j)
        fd_norm.append(fd_j / v_j)
        nd_slo.append(nd_s)
        fd_slo.append(fd_s)
        M[f"MotClus{mtag}MJ"] = f"{nd_j:.3f}" if nd_j < 2.0 else f"{nd_j:.2f}"
        M[f"MotClus{mtag}PdJ"] = f"{fd_j:.3f}" if fd_j < 2.0 else f"{fd_j:.2f}"
        M[f"MotClus{mtag}MP"] = f"{nd_p:.0f}"
        M[f"MotClus{mtag}PdP"] = f"{fd_p:.0f}"
        M[f"MotClus{mtag}MSlo"] = f"{nd_s:.1f}"
        M[f"MotClus{mtag}PdSlo"] = f"{fd_s:.1f}"
        M[f"MotClus{mtag}PdSav"] = f"{100.0 * (nd_j - fd_j) / max(1e-9, nd_j):.1f}"
        M[f"MotClus{mtag}MSav"] = f"{100.0 * (fd_j - nd_j) / max(1e-9, fd_j):.1f}"
        clus_rows.append({"cell_id": cid, "source": "live" if is_live_5 else "des_preview",
                          "vllm_jgt": round(v_j, 4), "mixed_jgt": round(nd_j, 4), "mixed_slo": round(nd_s, 2),
                          "pd_jgt": round(fd_j, 4), "pd_slo": round(fd_s, 2)})
    pd.DataFrame(clus_rows).to_csv(CSV_MOT / "fig4b_static_5regime.csv", index=False)

    xc = np.arange(len(c_labels))
    bw = 0.34
    bars_nd = ax_b.bar(xc - bw / 2, nd_norm, bw, color=c_orange, label="Static Mixed (+DVFS)")
    bars_fd = ax_b.bar(xc + bw / 2, fd_norm, bw, color=c_blue, label="Static PD (+DVFS)")
    for idx_c, (b_m, b_p, sm_m, sm_p) in enumerate(zip(bars_nd, bars_fd, nd_slo, fd_slo)):
        if sm_m < 90.0:
            b_m.set_hatch("///"); b_m.set_edgecolor(c_red); b_m.set_linewidth(1.0)
            ax_b.text(b_m.get_x() + b_m.get_width() / 2, b_m.get_height() + 0.025, f"\u00d7{sm_m:.0f}%",
                      ha="center", va="bottom", color=c_red, fontsize=5.6, fontweight="bold")
        if sm_p < 90.0:
            b_p.set_hatch("///"); b_p.set_edgecolor(c_red); b_p.set_linewidth(1.0)
            ax_b.text(b_p.get_x() + b_p.get_width() / 2 + 0.03, b_p.get_height() + 0.025, f"\u00d7{sm_p:.0f}%",
                      ha="center", va="bottom", color=c_red, fontsize=5.6, fontweight="bold")
        elif sm_m >= 90.0 and sm_p >= 90.0:
            if nd_norm[idx_c] < fd_norm[idx_c]:
                gain = 100.0 * (fd_norm[idx_c] - nd_norm[idx_c]) / fd_norm[idx_c]
                ax_b.text(b_m.get_x() + b_m.get_width() / 2, b_m.get_height() + 0.022, f"-{gain:.0f}%",
                          ha="center", va="bottom", color=c_orange, fontsize=5.7, fontweight="bold")
            else:
                gain = 100.0 * (nd_norm[idx_c] - fd_norm[idx_c]) / nd_norm[idx_c]
                ax_b.text(b_p.get_x() + b_p.get_width() / 2 + 0.02, b_p.get_height() + 0.022, f"-{gain:.0f}%",
                          ha="center", va="bottom", color=c_blue, fontsize=5.7, fontweight="bold")

    ax_b.axhline(1.0, color=c_gray, linestyle=":", linewidth=1.0, label="vLLM (1.0\u00d7)")
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(c_labels, fontsize=6.3)
    ax_b.set_ylabel("Norm. J / Good Tok. (\u2193)", fontsize=6.8, labelpad=2.2)
    ax_b.set_ylim(0.0, 1.16)
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=3, frameon=False,
                fontsize=5.4, columnspacing=0.45, handlelength=1.1, handletextpad=0.25)

    fig.subplots_adjust(left=0.065, right=0.988, top=0.825, bottom=0.425)
    pos_a0, pos_a2 = ax_a_list[0].get_position(), ax_a_list[-1].get_position()
    cax = fig.add_axes([pos_a0.x0, 0.195, pos_a2.x1 - pos_a0.x0, 0.042])
    cax.grid(False)
    cbar = fig.colorbar(im_last, cax=cax, orientation="horizontal")
    cbar.set_label("PD Saving vs. Mixed (%) [Red: Mixed | Blue: PD | \u00d7: Mixed Fail]", fontsize=5.3, labelpad=1.0)
    cbar.ax.tick_params(labelsize=5.4, pad=0.5)

    pos_b = ax_b.get_position()
    tag = "Live 8\u00d7L20" if is_live_5 else "8\u00d7L20 DES Preview"
    fig.text(0.5 * (pos_a0.x0 + pos_a2.x1), 0.015, "(a) 2D Request & Prefix-Hit Crossover (Llama-3.1-8B, B=16)",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
    fig.text(0.5 * (pos_b.x0 + pos_b.x1), 0.015, f"(b) 5-Regime Static Crossover ({tag})",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#111111")
    fig.savefig(FIG_MOT / "fig4_crossover_apc.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Live 8xL20 Dynamic Baseline Failure Macros for §3.3 Prose (NO Fig. 3)
    # -----------------------------------------------------------------------
    diur_p = art_l20 / "diurnal" / "exp4_aligned_diurnal_30min.csv"
    if diur_p.is_file():
        d_map = {r["system"]: r for r in _csv.DictReader(diur_p.open("r", encoding="utf-8", newline=""))}
        for sys_k, tag_k in (("vllm", "Vllm"), ("distserve", "Dist"), ("dynamollm", "Dyn"), ("ecoserve", "Eco")):
            if sys_k in d_map:
                r = d_map[sys_k]
                M[f"MotDiur{tag_k}Slo"] = f"{float(r['slo_attainment_pct']):.1f}"
                M[f"MotDiur{tag_k}Wt"] = f"{float(r['worst_tenant_slo_pct']):.1f}"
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
def process_exp0_and_live(M: Dict[str, str]) -> Dict[str, object]:
    exp0 = json.loads((V3_PROFILES_DIR / "exp0_env_and_planner_overhead.json").read_text()) if (V3_PROFILES_DIR / "exp0_env_and_planner_overhead.json").exists() else json.loads((V3_DIR / "exp0_env_and_planner_overhead.json").read_text())
    p8 = exp0["planner_overhead_8gpu"]
    p64 = exp0["planner_overhead_64gpu"]
    M["PlannerEightPFiftyUs"] = f"{p8['p50_us']:.1f}"
    M["PlannerEightPNinetyFiveUs"] = f"{p8['p95_us']:.1f}"
    M["PlannerEightCand"] = fmt_int(p8["candidates_evaluated"])
    M["PlannerEightIters"] = str(int(p8["iterations"]))
    M["PlannerSixtyFourPFiftyMs"] = f"{p64['p50_us']/1000.0:.2f}"
    M["PlannerSixtyFourPNinetyFiveMs"] = f"{p64['p95_us']/1000.0:.2f}"
    M["PlannerSixtyFourCand"] = fmt_int(p64["candidates_evaluated"])
    M["PlannerSixtyFourIters"] = str(int(p64["iterations"]))

    # --- Live 3-Point Gate (STRICT C1: GPU-ONLY NVML; NEVER cite gate RAPL!) ---
    dfg = pd.read_csv(V3_CORE_DIR / "gate_live_3pt.csv")
    vg = dfg[dfg["system"] == "vllm"].set_index(["model", "workload"])
    dfg["v_gpu"] = [vg.loc[(r.model, r.workload), "j_per_good_token"] for r in dfg.itertuples()]
    dfg["v_slo"] = [vg.loc[(r.model, r.workload), "slo_attainment_pct"] for r in dfg.itertuples()]
    dfg["pass"]  = dfg["slo_attainment_pct"] >= 90.0
    dfg["iso"]   = dfg["pass"] & (dfg["v_slo"] >= 90.0)
    dfg["gpu_sav_pct"] = (1.0 - dfg["j_per_good_token"] / dfg["v_gpu"]) * 100.0

    rg = dfg[dfg["system"] == "rift"]
    M["GateRiftPass"] = f"{int(rg['pass'].sum())}/{len(rg)}"
    M["GateRiftGpuGeo"] = f"{(1.0 - geomean(rg['j_per_good_token']/rg['v_gpu']))*100:.2f}"
    # Report ALL gate baselines transparently (NoDG+DVFS, EcoServe, FuDG+DVFS alongside RiftServe)
    nodg_g = dfg[dfg["system"] == "nodg_dvfs"].set_index(["model", "workload"])
    eco_g  = dfg[dfg["system"] == "ecoserve"].set_index(["model", "workload"])
    fudg_g = dfg[dfg["system"] == "fudg_dvfs"].set_index(["model", "workload"])
    M["GateNoDgPass"] = f"{int(nodg_g['pass'].sum())}/{len(nodg_g)}"
    M["GateNoDgGpuGeo"] = f"{(1.0 - geomean(nodg_g[nodg_g['iso']]['j_per_good_token']/nodg_g[nodg_g['iso']]['v_gpu']))*100:.2f}"
    M["GateEcoPass"] = f"{int(eco_g['pass'].sum())}/{len(eco_g)}"
    M["GateEcoGpuGeo"] = f"{(1.0 - geomean(eco_g[eco_g['iso']]['j_per_good_token']/eco_g[eco_g['iso']]['v_gpu']))*100:.2f}"
    # Common pass cells (2/3 where fudg_dvfs also passes)
    common_mask = [bool(fudg_g.loc[(r.model, r.workload), "pass"]) for r in rg.itertuples()]
    M["GateRiftCommonGpuGeo"] = f"{(1.0 - geomean(rg[common_mask]['j_per_good_token']/rg[common_mask]['v_gpu']))*100:.2f}"
    M["GateFudgPass"] = f"{int(fudg_g['pass'].sum())}/{len(fudg_g)}"
    M["GateFudgGpuGeo"] = f"{(1.0 - geomean(fudg_g[fudg_g['iso']]['j_per_good_token']/fudg_g[fudg_g['iso']]['v_gpu']))*100:.2f}"
    M["GateFudgQwenMixSlo"] = f"{float(fudg_g.loc[('Qwen3-30B-A3B-FP8', 'multi_tenant_mix'), 'slo_attainment_pct']):.1f}"
    # Honest disclosure on pre-fix Qwen3-30B Multi-Tenant Mix where NoDG+DVFS edged pre-fix RiftServe
    rg_idx = rg.set_index(["model", "workload"])
    qm_key = ("Qwen3-30B-A3B-FP8", "multi_tenant_mix")
    M["GateNoDgQwenMixGpuSav"] = f"{float(nodg_g.loc[qm_key, 'gpu_sav_pct']):.2f}"
    M["GateNoDgQwenMixSlo"] = f"{float(nodg_g.loc[qm_key, 'slo_attainment_pct']):.2f}"
    M["GateRiftQwenMixGpuSavTwo"] = f"{float(rg_idx.loc[qm_key, 'gpu_sav_pct']):.2f}"
    M["GateRiftQwenMixSlo"] = f"{float(rg_idx.loc[qm_key, 'slo_attainment_pct']):.2f}"
    ag_v = dfg[(dfg["workload"] == "agentic_rag_cot") & (dfg["system"] == "vllm")].iloc[0]
    ag_r = dfg[(dfg["workload"] == "agentic_rag_cot") & (dfg["system"] == "rift")].iloc[0]
    M["GateContamHostVllmW"] = f"{ag_v['host_cpu_dram_kj']*1000.0/ag_v['duration_s']:.0f}"
    M["GateContamHostRiftW"] = f"{ag_r['host_cpu_dram_kj']*1000.0/ag_r['duration_s']:.0f}"

    for mod, wl, key in [
        ("Llama-3.1-8B-Instruct", "azure_code", "GateAzureGpuSav"),
        ("Llama-3.1-8B-Instruct", "agentic_rag_cot", "GateAgenticGpuSav"),
        ("Qwen3-30B-A3B-FP8",     "multi_tenant_mix", "GateQwenMixGpuSav"),
    ]:
        row = rg[(rg["model"] == mod) & (rg["workload"] == wl)].iloc[0]
        M[key] = f"{row['gpu_sav_pct']:.1f}"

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
    rapl_contam_n = int((rapl_pos["_host_w"] > RAPL_CLEAN_MAX_W).sum())
    rapl_ok = rapl_pos[rapl_pos["_host_w"] <= RAPL_CLEAN_MAX_W].copy()
    M["DesRaplContamRows"] = str(rapl_contam_n)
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
    df2["v_slo"] = [float(v2.loc[(r.model, r.workload, r.rate_rps), "slo_attainment_pct"]) for r in df2.itertuples()]
    df2["v_host_w"] = [float(v2.loc[(r.model, r.workload, r.rate_rps), "_host_w"]) for r in df2.itertuples()]
    df2["pass"]  = df2["slo_attainment_pct"] >= 90.0
    df2["iso"]   = df2["pass"] & (df2["v_slo"] >= 90.0)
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

    sys_order = ["vllm", "ecoserve", "dynamollm", "distserve", "greenllm", "rift"]
    sys_macro = {
        "vllm": "Vllm", "ecoserve": "Eco", "dynamollm": "Dyn",
        "distserve": "Dist", "greenllm": "Grn", "rift": "Rift",
    }
    agg_rows = []
    for s in sys_order:
        g = df2[df2["system"] == s]
        iso = g[g["iso"]]
        iso_ws = iso[iso["clean_rapl_pair"]]
        gpu_sav = (1.0 - geomean(iso["j_per_good_token"] / iso["v_gpu"])) * 100.0 if len(iso) else 0.0
        ws_sav  = (1.0 - geomean(iso_ws["whole_server_j_per_good_token"] / iso_ws["v_ws"])) * 100.0 if len(iso_ws) else 0.0
        n_p = int(g["pass"].sum())
        tot = len(g)
        m_slo = float(g["slo_attainment_pct"].mean()) if tot > 0 else 0.0
        agg_rows.append({
            "system": s, "pass": n_p, "total": tot, "mean_slo": m_slo,
            "gpu_sav": gpu_sav, "ws_sav": ws_sav, "iso_n": len(iso),
        })
        k = sys_macro[s]
        M[f"Live{k}Pass"] = f"{n_p}/{tot}"
        M[f"Live{k}PassPct"] = f"{(n_p / tot * 100.0) if tot > 0 else 0.0:.1f}"
        M[f"Live{k}GpuSav"] = f"{gpu_sav:.2f}"
        M[f"Live{k}WsSav"] = f"{ws_sav:.2f}"
        M[f"Live{k}MeanSlo"] = f"{m_slo:.1f}"
    grn_df = df2[df2["system"] == "greenllm"]
    M["LiveGrnCollapsedCells"] = str(int(((grn_df["v_slo"] >= 90.0) & (~grn_df["pass"])).sum()))
    # Head-to-head Iso-SLO common-pass comparison against GreenLLM (eliminates survivorship bias)
    live_grn_keys = {
        (r.model, r.workload, r.rate_rps)
        for r in grn_df[grn_df["iso"]].itertuples()
    }
    live_rift_keys = {
        (r.model, r.workload, r.rate_rps)
        for r in df2[(df2["system"] == "rift") & df2["iso"]].itertuples()
    }
    live_com_grn = live_grn_keys & live_rift_keys
    lr_com = df2[(df2["system"] == "rift") & np.array([((r.model, r.workload, r.rate_rps) in live_com_grn) for r in df2.itertuples()], dtype=bool)]
    lg_com = df2[(df2["system"] == "greenllm") & np.array([((r.model, r.workload, r.rate_rps) in live_com_grn) for r in df2.itertuples()], dtype=bool)]
    M["LiveGrnCommonCells"] = str(len(live_com_grn))
    M["LiveRiftVsGrnCommonGpuSav"] = f"{(1.0 - geomean(lr_com['j_per_good_token']/lr_com['v_gpu']))*100:.2f}" if len(lr_com) else "0.00"
    M["LiveGrnCommonGpuSav"] = f"{(1.0 - geomean(lg_com['j_per_good_token']/lg_com['v_gpu']))*100:.2f}" if len(lg_com) else "0.00"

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
        iso = gr[gr["iso"]]
        iso_ws = iso[iso["clean_rapl_pair"]]
        g_sav = (1.0 - geomean(iso["j_per_good_token"] / iso["v_gpu"])) * 100.0 if len(iso) else 0.0
        w_sav = (1.0 - geomean(iso_ws["whole_server_j_per_good_token"] / iso_ws["v_ws"])) * 100.0 if len(iso_ws) else 0.0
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

    pd.DataFrame(agg_rows).to_csv(CSV_EVAL / "fig7a_live_stage1_aggregate.csv", index=False)
    df_cur.to_csv(CSV_EVAL / "fig7b_live_stage1_per_curve.csv", index=False)

    # --- Fig. 7: Live 8xL20 Hardware Main Results ---
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.02))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.405, wspace=0.23)

    # Panel (a): Per-system GPU-only vs Whole-Server RAPL saving + pass fraction
    plot_sys = [r for r in agg_rows if r["system"] != "vllm"]
    xa = np.arange(len(plot_sys))
    w = 0.35
    for i, r in enumerate(plot_sys):
        st = SYS_STYLE[r["system"]]
        if r["system"] == "greenllm":
            # Visually flag GreenLLM's 21/36 (-8 feasible cells) SLO collapse backdrop
            ax_a.axvspan(i - 0.45, i + 0.45, color="#FADBD8", alpha=0.42, zorder=0.5)
        ax_a.bar(i - w/2, r["gpu_sav"], width=w * 0.94, color=st["color"], hatch=st["hatch"],
                 edgecolor="#222222", lw=0.45, zorder=4)
        ax_a.bar(i + w/2, r["ws_sav"], width=w * 0.94, color=st["color"], alpha=0.48, hatch="..",
                 edgecolor="#222222", lw=0.45, zorder=4)
        top_y = max(r["gpu_sav"], r["ws_sav"], 0.0)
        if r["gpu_sav"] >= 0:
            ax_a.text(i - w/2 - 0.035, r["gpu_sav"] + 0.7, f"{r['gpu_sav']:.1f}", ha="center", va="bottom",
                      fontsize=6.2, fontweight="bold" if r["system"] == "rift" else "normal",
                      color="#1B4F72" if r["system"] == "rift" else "#111111", zorder=6)
        else:
            ax_a.text(i - w/2 - 0.045, r["gpu_sav"] - 0.7, fmt_signed_minus(r["gpu_sav"]), ha="center", va="top",
                      fontsize=6.1, color="#333333", zorder=6)
        if r["ws_sav"] >= 0:
            ax_a.text(i + w/2 + 0.035, r["ws_sav"] + 0.7, f"{r['ws_sav']:.1f}", ha="center", va="bottom",
                      fontsize=6.1, color="#333333", zorder=6)
        else:
            ax_a.text(i + w/2 + 0.045, r["ws_sav"] - 0.7, fmt_signed_minus(r["ws_sav"]), ha="center", va="top",
                      fontsize=6.1, color="#555555", zorder=6)
        # Pass-rate badge cleanly above bars; emphasize GreenLLM's collapse unmistakably
        is_ok = (r["pass"] >= agg_rows[0]["pass"])
        p_col = "#1B4F72" if is_ok else "#922B21"
        badge_txt = f"{r['pass']}/{r['total']}!" if r["system"] == "greenllm" else f"{r['pass']}/{r['total']}"
        ax_a.text(i, top_y + 5.4, badge_txt, ha="center", va="bottom",
                  fontsize=6.2, fontweight="bold", color=p_col,
                  bbox=dict(boxstyle="round,pad=0.11", fc="#F4F8FB" if is_ok else "#FADBD8",
                            ec=p_col, lw=0.95 if r["system"] == "greenllm" else 0.50), zorder=7)

    ax_a.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([SYS_STYLE[r["system"]]["label"] for r in plot_sys], fontsize=6.6)
    ax_a.set_ylabel("Iso-SLO Saving vs. vLLM (%)", fontsize=7.0, labelpad=2.5)
    ax_a.set_xlabel(f"System (Live Stage 1: {n_curves}/15 Curves; vLLM Pass {agg_rows[0]['pass']}/{agg_rows[0]['total']})", labelpad=20.0)
    ax_a.set_ylim(-6.0, 40.5)
    ax_a.set_yticks([0, 10, 20, 30, 40])

    # Panel (b): Per-curve RIFT saving (GPU-only vs Whole-Server RAPL) + 3-Pt Gate (GPU-only)
    # Uniform integer precision across all bars (exact decimals reported in prose/caption)
    n_c = len(df_cur)
    xb = np.arange(n_c + 1, dtype=float)
    xb[-1] += 0.22
    wb = 0.37 if n_c <= 9 else 0.38
    val_fs = 6.1 if n_c <= 9 else 5.4
    tick_fs = 6.0 if n_c <= 9 else 5.2
    for i, r in df_cur.iterrows():
        ax_b.bar(xb[i] - wb/2, r["gpu_sav"], width=wb * 0.92, color="#1B4F72", edgecolor="#222222", lw=0.45, zorder=4)
        ax_b.bar(xb[i] + wb/2, r["ws_sav"],  width=wb * 0.92, color="#5499C7", hatch="..", edgecolor="#222222", lw=0.45, zorder=4)
        ax_b.text(xb[i] - wb/2 - 0.025, r["gpu_sav"] + 0.9, f"{r['gpu_sav']:.0f}", ha="center", va="bottom",
                  fontsize=val_fs, fontweight="bold", color="#1B4F72", zorder=6)
        if n_c <= 10:
            ax_b.text(xb[i] + wb/2 + 0.025, r["ws_sav"] + 0.9, f"{r['ws_sav']:.0f}", ha="center", va="bottom",
                      fontsize=val_fs - 0.25, color="#2C3E50", zorder=6)

    # 3-Pt Live Gate bar (RiftServe GPU-only NVML ONLY — RiftServe navy #1B4F72 w/ crisp hatch, never EcoServe teal!)
    gate_val = float(M["GateRiftGpuGeo"])
    ax_b.bar(xb[-1], gate_val, width=wb * 1.1, facecolor="#1B4F72", edgecolor="#D4E6F1", hatch="///", lw=0.0, zorder=4)
    ax_b.bar(xb[-1], gate_val, width=wb * 1.1, facecolor="none", edgecolor="#222222", lw=0.5, zorder=4.5)
    ax_b.text(xb[-1], gate_val + 0.9, f"{gate_val:.0f}*", ha="center", va="bottom",
              fontsize=val_fs, fontweight="bold", color="#1B4F72", zorder=6)
    ax_b.axvline(n_c - 0.39, color="#7F8C8D", ls=":", lw=0.85, zorder=3)

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(list(df_cur["label"]) + ["3-Pt Gate*"], fontsize=tick_fs, rotation=22 if n_c <= 8 else 32, ha="right")
    ax_b.set_ylabel("RiftServe Saving (%)", fontsize=7.0, labelpad=2.5)
    ax_b.set_xlabel("Completed Live 8\u00d7L20 Curves & Gate (*GPU-Only)", labelpad=1.5)
    ax_b.set_ylim(0, 52.0)
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])

    # Neutral grey swatches apply cleanly to all system colors in Panel (a) and RiftServe navy in Panel (b)
    leg_h = [
        Patch(facecolor="#566573", edgecolor="#222222", lw=0.45, label="GPU-Only NVML (Solid)"),
        Patch(facecolor="#AEB6BF", hatch="..", edgecolor="#222222", lw=0.45, label="Whole-Server RAPL (Dotted)"),
        Patch(facecolor="#1B4F72", hatch="///", edgecolor="#D4E6F1", lw=0.55, label="RiftServe 3-Pt Gate (NVML*)"),
        Patch(facecolor="#FADBD8", edgecolor="#922B21", lw=0.75, label="Red Badge: SLO Pass (<vLLM)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=4, frameon=False, fontsize=6.2, handlelength=1.25, handletextpad=0.30, columnspacing=0.75)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Live 8\u00d7L20 Per-System Saving & SLO Coverage"),
        (ax_b, "(b) RiftServe Live Curves (NVML vs. Whole-Server)"),
    ], y_fig=0.015)

    fig.savefig(FIG_EVAL / "fig7_eval_live_main.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)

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
def process_exp2c(M: Dict[str, str]):
    df2c = pd.read_csv(V3_RATE_DIR / "exp2c_des_full_rate_sweep.csv")
    v2c = df2c[df2c["system"] == "vllm"].set_index(["model", "workload", "load_fraction", "seed"])
    df2c["v_j"] = [float(v2c.loc[(r.model, r.workload, r.load_fraction, r.seed), "j_per_good_token"]) for r in df2c.itertuples()]
    df2c["v_slo"] = [float(v2c.loc[(r.model, r.workload, r.load_fraction, r.seed), "slo_attainment_pct"]) for r in df2c.itertuples()]
    df2c["pass"] = df2c["slo_attainment_pct"] >= 90.0
    df2c["iso"] = df2c["pass"] & (df2c["v_slo"] >= 90.0)
    df2c["norm_j"] = df2c["j_per_good_token"] / df2c["v_j"]

    M["DesSweepTotalRuns"] = fmt_int(len(df2c))
    M["DesSweepSeeds"] = str(df2c["seed"].nunique())
    M["DesSweepPerSysCells"] = fmt_int(len(df2c[df2c["system"] == "rift"]))

    sys_map = {
        "vllm": "Vllm", "nodg_dvfs": "NoDg", "distserve": "Dist", "fudg_dvfs": "FuDg",
        "dynamollm": "Dyn", "ecoserve": "Eco", "greenllm": "Grn", "rift": "Rift",
    }
    for s, k in sys_map.items():
        g = df2c[df2c["system"] == s]
        iso = g[g["iso"]]
        seed_savs = [
            (1.0 - geomean(gs[gs["iso"]]["norm_j"])) * 100.0
            for _, gs in g.groupby("seed")
            if len(gs[gs["iso"]])
        ]
        seed_std = float(np.std(seed_savs, ddof=1)) if len(seed_savs) > 1 else 0.0
        M[f"Des{k}PassCount"] = fmt_int(int(g["pass"].sum()))
        M[f"Des{k}PassPct"] = f"{g['pass'].mean()*100:.1f}"
        M[f"Des{k}IsoSav"] = f"{(1.0 - geomean(iso['norm_j']))*100:.2f}"
        M[f"Des{k}IsoStd"] = f"{seed_std:.2f}"
        M[f"Des{k}AllSav"] = f"{(1.0 - geomean(g['norm_j']))*100:.2f}"

    # Key comparative deltas & head-to-head Iso-SLO common-pass GeoMeans (zero survivorship bias)
    M["DesRiftOverNoDgPp"] = f"{float(M['DesRiftIsoSav']) - float(M['DesNoDgIsoSav']):.2f}"
    M["DesRiftOverFuDgPassPp"] = f"{float(M['DesRiftPassPct']) - float(M['DesFuDgPassPct']):.1f}"
    r_iso_keys = {
        (r.model, r.workload, r.load_fraction, r.seed)
        for r in df2c[(df2c["system"] == "rift") & df2c["iso"]].itertuples()
    }
    for base_s, tag in [("greenllm", "Grn"), ("fudg_dvfs", "FuDg")]:
        b_iso_keys = {
            (r.model, r.workload, r.load_fraction, r.seed)
            for r in df2c[(df2c["system"] == base_s) & df2c["iso"]].itertuples()
        }
        com_keys = r_iso_keys & b_iso_keys
        sr = df2c[(df2c["system"] == "rift") & np.array([((r.model, r.workload, r.load_fraction, r.seed) in com_keys) for r in df2c.itertuples()], dtype=bool)]
        sb = df2c[(df2c["system"] == base_s) & np.array([((r.model, r.workload, r.load_fraction, r.seed) in com_keys) for r in df2c.itertuples()], dtype=bool)]
        r_com_sav = (1.0 - geomean(sr["norm_j"])) * 100.0 if len(sr) else 0.0
        b_com_sav = (1.0 - geomean(sb["norm_j"])) * 100.0 if len(sb) else 0.0
        M[f"Des{tag}CommonCells"] = str(len(com_keys))
        M[f"DesRiftVs{tag}CommonSav"] = f"{r_com_sav:.2f}"
        M[f"Des{tag}CommonSav"] = f"{b_com_sav:.2f}"
    M["DesFuDgOverRiftCommonPp"] = f"{float(M['DesFuDgCommonSav']) - float(M['DesRiftVsFuDgCommonSav']):.2f}"
    r_tot_pass = int(df2c[df2c["system"] == "rift"]["pass"].sum())
    f_tot_pass = int(df2c[df2c["system"] == "fudg_dvfs"]["pass"].sum())
    M["DesRiftOverFuDgExtraPass"] = str(r_tot_pass - f_tot_pass)
    # Failure attribution across the 45/700 RiftServe misses
    r_fail = df2c[(df2c["system"] == "rift") & (~df2c["pass"])]
    M["DesRiftFailCount"] = str(len(r_fail))
    M["DesRiftFailFullLoad"] = str(int((r_fail["load_fraction"] >= 0.999).sum()))
    M["DesRiftFailHighLoad"] = str(int((r_fail["load_fraction"] >= 0.849).sum()))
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

    # Mooncake highlight & exact low-load handoff-tail telemetry + live exp2b anchor
    mc_r = df2c[(df2c["workload"] == "mooncake_toolagent") & (df2c["system"] == "rift")]
    mc_f = df2c[(df2c["workload"] == "mooncake_toolagent") & (df2c["system"] == "fudg_dvfs")]
    mc_g = df2c[(df2c["workload"] == "mooncake_toolagent") & (df2c["system"] == "greenllm")]
    M["DesMoonRiftPass"] = f"{int(mc_r['pass'].sum())}/{len(mc_r)}"
    M["DesMoonFuDgPass"] = f"{int(mc_f['pass'].sum())}/{len(mc_f)}"
    M["DesMoonGrnPass"]  = f"{int(mc_g['pass'].sum())}/{len(mc_g)}"
    M["DesMoonRiftHybridPct"] = f"{mc_r['frac_time_hybrid_sedg'].mean()*100:.1f}"
    M["DesMoonRiftMixedPct"] = f"{mc_r['frac_time_pure_mixed'].mean()*100:.1f}"
    M["DesMoonRiftIsoSav"] = f"{(1.0 - geomean(mc_r[mc_r['iso']]['norm_j']))*100:.1f}"

    # Pure-PD low-load (0.25) Qwen3-30B telemetry proving Token 1->2 handoff tail (NOT PCIe saturation!)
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
    # Live Stage-7 Mooncake anchor (exp2b_aligned_mooncake_anchor.csv) baselines
    p_mc_live = V3_RATE_DIR / "exp2b_aligned_mooncake_anchor.csv"
    if p_mc_live.exists() and p_mc_live.stat().st_size > 100:
        d_mc_l = pd.read_csv(p_mc_live).drop_duplicates(subset=["system"], keep="last").set_index("system")
        v_mc_j = float(d_mc_l.loc["vllm", "j_per_good_token"])
        M["LiveMoonAnchorRate"] = f"{float(d_mc_l.loc['vllm', 'rate_rps']):.1f}"
        M["LiveMoonDistSlo"] = f"{float(d_mc_l.loc['distserve', 'slo_attainment_pct']):.1f}"
        M["LiveMoonGrnSlo"] = f"{float(d_mc_l.loc['greenllm', 'slo_attainment_pct']):.1f}"
        M["LiveMoonGrnSav"] = f"{(1.0 - float(d_mc_l.loc['greenllm', 'j_per_good_token']) / v_mc_j) * 100.0:.1f}"
    else:
        M["LiveMoonAnchorRate"] = "0.0"
        M["LiveMoonDistSlo"] = "0.0"
        M["LiveMoonGrnSlo"] = "0.0"
        M["LiveMoonGrnSav"] = "0.0"

    # Fig. 8: 5-Seed DES Sweep
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 1.94))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.315, wspace=0.22)

    sys_lines = ["rift", "fudg_dvfs", "greenllm", "nodg_dvfs", "dynamollm", "distserve", "ecoserve"]
    lfs = sorted(df2c["load_fraction"].unique())
    rows_8a = []
    for sys in sys_lines:
        st = SYS_STYLE[sys]
        savs, stds = [], []
        for lf in lfs:
            sub = df2c[(df2c["load_fraction"] == lf) & (df2c["system"] == sys)]
            ok = sub[sub["iso"]]
            sav = (1.0 - geomean(ok["norm_j"])) * 100.0 if len(ok) else np.nan
            s_savs = [
                (1.0 - geomean(gs[gs["iso"]]["norm_j"])) * 100.0
                for _, gs in sub.groupby("seed")
                if len(gs[gs["iso"]])
            ]
            sd = float(np.std(s_savs, ddof=1)) if len(s_savs) > 1 else 0.0
            savs.append(sav)
            stds.append(sd)
            rows_8a.append({"system": sys, "load_fraction": lf, "iso_sav": round(sav, 2),
                            "seed_std": round(sd, 2), "pass": int(len(ok)), "total": len(sub)})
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

    pd.DataFrame(rows_8a).to_csv(CSV_EVAL / "fig8a_des_load_sweep.csv", index=False)

    # Annotate RIFT pass-rate & key load points cleanly (21.9% positioned above curves in open white space!)
    r_map = {r["load_fraction"]: r["iso_sav"] for r in rows_8a if r["system"] == "rift"}
    ax_a.annotate(f"RiftServe: {r_map[0.25]:.1f}%\n({M['DesRiftPassPct']}% pass)",
                  xy=(0.25, r_map[0.25]), xytext=(0.31, 38.2),
                  fontsize=6.2, fontweight="bold", color="#1B4F72",
                  arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.75), zorder=10)
    ax_a.annotate(f"{r_map[0.65]:.1f}%",
                  xy=(0.65, r_map[0.65] + 0.8), xytext=(0.64, 30.8),
                  fontsize=6.2, fontweight="bold", color="#1B4F72", ha="center", va="bottom",
                  bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="#A9CCE3", lw=0.45, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.70), zorder=10)
    ax_a.text(1.03, 46.2, f"All-cell #1: RiftServe {M['DesRiftAllSav']}%\n(FuDG {M['DesFuDgPassPct']}%, Grn {M['DesGrnPassPct']}% pass)",
              fontsize=6.1, color="#2C3E50", ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#BFC9CA", lw=0.5, alpha=0.95), zorder=9)

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xlabel("Normalized Load Fraction", labelpad=11.0)
    ax_a.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_a.set_xticks(lfs)
    ax_a.set_xticklabels([f"{v:.2f}" for v in lfs])
    ax_a.set_xlim(0.21, 1.05)
    ax_a.set_ylim(-1.0, 48.0)
    ax_a.set_yticks([0, 10, 20, 30, 40])

    # Panel (b): ALL 7 systems (including DistServe — zero silent omission!)
    wl_order = ["sharegpt", "azure_code", "longbench_ext", "reasoning_cot",
                "agentic_rag_cot", "mooncake_toolagent", "multi_tenant_mix"]
    sys_bars = ["fudg_dvfs", "greenllm", "distserve", "ecoserve", "dynamollm", "nodg_dvfs", "rift"]
    n_sb = len(sys_bars)
    x_w = np.arange(len(wl_order), dtype=float)
    bw = 0.114
    rows_8b = []
    for s_idx, sys in enumerate(sys_bars):
        st = SYS_STYLE[sys]
        offset = (s_idx - (n_sb - 1) / 2.0) * bw
        vals, passes = [], []
        for wl in wl_order:
            sub = df2c[(df2c["workload"] == wl) & (df2c["system"] == sys)]
            ok = sub[sub["iso"]]
            sav = (1.0 - geomean(ok["norm_j"])) * 100.0 if len(ok) else 0.0
            vals.append(sav)
            passes.append(int(sub["pass"].sum()))
            rows_8b.append({"workload": wl, "system": sys, "iso_sav": round(sav, 2), "pass": int(sub["pass"].sum())})
        bars = ax_b.bar(x_w + offset, vals, width=bw * 0.90, color=st["color"], hatch=st["hatch"],
                        edgecolor="#222222", lw=0.40, zorder=4)
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            if sys == "rift":
                dx_r = +0.03 if bi == 4 else 0.0
                ax_b.text(bar.get_x() + bar.get_width() * 0.50 + dx_r, h + 1.0, f"{h:.0f}",
                          ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#1B4F72", zorder=6)

    pd.DataFrame(rows_8b).to_csv(CSV_EVAL / "fig8b_des_per_workload.csv", index=False)

    mc_r_pct = int(round(mc_r["pass"].mean() * 100))
    mc_f_pct = int(round(mc_f["pass"].mean() * 100))
    mc_g_pct = int(round(mc_g["pass"].mean() * 100))
    mc_hyb_pct = int(round(mc_r["frac_time_hybrid_sedg"].mean() * 100))
    # Point Mooncake arrow cleanly above the FuDG+DVFS bar top (x=4.658, h=20.45%), well clear of Agentic "23"
    ax_b.annotate(f"Mooncake pass:\nRiftServe {mc_r_pct}% ({mc_hyb_pct}% Hybrid)\nFuDG {mc_f_pct}%, Grn {mc_g_pct}%",
                  xy=(4.658, 22.0), xytext=(2.75, 35.5),
                  fontsize=6.1, color="#7B241C",
                  bbox=dict(boxstyle="round,pad=0.15", fc="#FDEDEC", ec="#C0392B", lw=0.5, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.85, connectionstyle="arc3,rad=-0.22"), zorder=9)

    ax_b.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(x_w)
    ax_b.set_xticklabels([WORKLOAD_SHORT[w] for w in wl_order], fontsize=6.2, rotation=16, ha="right")
    ax_b.set_xlabel("Workload Trace (5-Seed GeoMean, 4 Models)", labelpad=3.0)
    ax_b.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_b.set_ylim(-3.0, 48.0)
    ax_b.set_yticks([0, 10, 20, 30, 40])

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
        (ax_a, "(a) Iso-SLO Energy Saving vs. Load Fraction (5-Seed DES)"),
        (ax_b, "(b) Per-Workload Iso-SLO Saving & Collapse Comparison"),
    ], y_fig=0.015)

    fig.savefig(FIG_EVAL / "fig8_eval_des_ratesweep.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)


# ===========================================================================
# 4. Evaluation: 5-Seed Scale-Out + Stress Preview (Fig. 9)
# ===========================================================================
def process_scaleout_and_stress(M: Dict[str, str]) -> Dict[str, bool]:
    scale_cfgs = [
        ("16 GPUs",       "exp6_scaleout_16gpu.csv",                         "Sixteen"),
        ("32 GPUs",       "exp6_scaleout_32gpu.csv",                         "ThirtyTwo"),
        ("64 GPUs",       "exp6_scaleout_64gpu.csv",                         "SixtyFour"),
        ("128 GPUs",      "exp6_scaleout_128gpu.csv",                        "OneTwentyEight"),
        ("64 GPUs\nNVL300", "exp6_scaleout_64gpu_nvlink300_roce50gbps.csv",  "NvlThree"),
        ("64 GPUs\nNVL900", "exp6_scaleout_64gpu_nvlink900_roce100gbps.csv", "NvlNine"),
    ]
    # Plot ALL 7 non-vLLM systems (including EcoServe — matching shared 7-system legend 1:1!)
    # EcoServe sits first (tiny ~0.4-1.1% bars, red 38 label on 128 GPUs in open left margin);
    # `rift` sits right of `nodg_dvfs` with centered blue % labels.
    sys_scale = ["ecoserve", "greenllm", "fudg_dvfs", "distserve", "dynamollm", "nodg_dvfs", "rift"]
    rows_9a = []
    sav_mat = {s: [] for s in sys_scale}
    std_mat = {s: [] for s in sys_scale}
    pass_mat = {s: [] for s in sys_scale}

    for lbl, fn, key in scale_cfgs:
        df = pd.read_csv(V3_SCALEOUT_DIR / fn)
        v = df[df["system"] == "vllm"].set_index(["model", "workload", "seed"])
        df["v_j"] = [float(v.loc[(r.model, r.workload, r.seed), "j_per_good_token"]) for r in df.itertuples()]
        df["v_slo"] = [float(v.loc[(r.model, r.workload, r.seed), "slo_attainment_pct"]) for r in df.itertuples()]
        df["pass"] = df["slo_attainment_pct"] >= 90.0
        df["iso"] = df["pass"] & (df["v_slo"] >= 90.0)
        for s in sys_scale:
            sub = df[df["system"] == s]
            ok = sub[sub["iso"]]
            sav = (1.0 - geomean(ok["j_per_good_token"] / ok["v_j"])) * 100.0 if len(ok) else 0.0
            s_savs = [
                (1.0 - geomean(gs[gs["iso"]]["j_per_good_token"] / gs[gs["iso"]]["v_j"])) * 100.0
                for _, gs in sub.groupby("seed")
                if len(gs[gs["iso"]])
            ]
            sd = float(np.std(s_savs, ddof=1)) if len(s_savs) > 1 else 0.0
            n_p = int(sub["pass"].sum())
            sav_mat[s].append(sav)
            std_mat[s].append(sd)
            pass_mat[s].append(n_p)
            rows_9a.append({"config": lbl.replace("\n", " "), "system": s,
                            "iso_sav": round(sav, 2), "seed_std": round(sd, 2),
                            "pass": n_p, "total": len(sub)})
            if s == "rift":
                M[f"ScaleRift{key}Sav"] = f"{sav:.2f}"
                M[f"ScaleRift{key}Std"] = f"{sd:.2f}"
                M[f"ScaleRift{key}Pass"] = f"{n_p}/{len(sub)}"
            elif s == "greenllm":
                M[f"ScaleGrn{key}Sav"] = f"{sav:.2f}"
                M[f"ScaleGrn{key}Std"] = f"{sd:.2f}"
                M[f"ScaleGrn{key}Pass"] = f"{n_p}/{len(sub)}"
            elif s == "fudg_dvfs":
                M[f"ScaleFuDg{key}Pass"] = f"{n_p}/{len(sub)}"
            elif s == "ecoserve":
                M[f"ScaleEco{key}Pass"] = f"{n_p}/{len(sub)}"
        if key == "NvlThree":
            # Honest disclosure of Qwen2.5-14B Agentic NVL300 gap vs GreenLLM
            q14_ag = df[(df["model"] == "Qwen2.5-14B-Instruct") & (df["workload"] == "agentic_rag_cot")]
            q14_r = q14_ag[(q14_ag["system"] == "rift") & q14_ag["iso"]]
            q14_g = q14_ag[(q14_ag["system"] == "greenllm") & q14_ag["iso"]]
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
    M["ScaleGrnGapThirtyTwoPp"] = f"{float(M['ScaleGrnThirtyTwoSav']) - float(M['ScaleRiftThirtyTwoSav']):.1f}"
    M["ScaleGrnGapSixtyFourPp"] = f"{float(M['ScaleGrnSixtyFourSav']) - float(M['ScaleRiftSixtyFourSav']):.1f}"
    M["ScaleGrnGapOneTwentyEightPp"] = f"{float(M['ScaleGrnOneTwentyEightSav']) - float(M['ScaleRiftOneTwentyEightSav']):.1f}"
    M["ScaleGrnGapNvlNinePp"] = f"{float(M['ScaleGrnNvlNineSav']) - float(M['ScaleRiftNvlNineSav']):.1f}"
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
    pd.DataFrame(rows_9a).to_csv(CSV_EVAL / "fig9a_scaleout_5seed.csv", index=False)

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
        df["v_slo"] = [float(v.loc[(r.model, r.workload, getattr(r, group_col)), "slo_attainment_pct"]) for r in df.itertuples()]
        df["pass"] = df["slo_attainment_pct"] >= 90.0
        df["iso"]  = df["pass"] & (df["v_slo"] >= 90.0)
        out = {}
        for s in ["distserve", "dynamollm", "ecoserve", "greenllm", "rift"]:
            sub = df[df["system"] == s]
            ok = sub[sub["iso"]]
            sav = (1.0 - geomean(ok["j_per_good_token"] / ok["v_j"])) * 100.0 if len(ok) else 0.0
            out[s] = (sav, int(sub["pass"].sum()), len(sub))
        return out

    st_slo = calc_stress_sav(df_slo, "slo_scale")
    st_cv  = calc_stress_sav(df_cv, "burst_cv")
    M["StressSloRiftSav"] = f"{st_slo['rift'][0]:.1f}"
    M["StressSloRiftPass"] = f"{st_slo['rift'][1]}/{st_slo['rift'][2]}"
    M["StressCvRiftSav"] = f"{st_cv['rift'][0]:.1f}"
    M["StressCvRiftPass"] = f"{st_cv['rift'][1]}/{st_cv['rift'][2]}"
    M["StressSloEcoPass"] = f"{st_slo['ecoserve'][1]}/{st_slo['ecoserve'][2]}"
    M["StressCvEcoPass"]  = f"{st_cv['ecoserve'][1]}/{st_cv['ecoserve'][2]}"
    M["StressSloGrnSav"]  = f"{st_slo['greenllm'][0]:.1f}"
    M["StressSloGrnPass"] = f"{st_slo['greenllm'][1]}/{st_slo['greenllm'][2]}"
    M["StressCvGrnSav"]   = f"{st_cv['greenllm'][0]:.1f}"
    M["StressCvGrnPass"]  = f"{st_cv['greenllm'][1]}/{st_cv['greenllm'][2]}"
    # Honest CV=4.0 cold-ShareGPT disclosure (GreenLLM vs RiftServe)
    v_cv4 = df_cv[(df_cv["burst_cv"] == 4.0) & (df_cv["system"] == "vllm")].set_index(["model", "workload"])
    for sys_k, tag_k in [("rift", "Rift"), ("greenllm", "Grn")]:
        sub4 = df_cv[(df_cv["burst_cv"] == 4.0) & (df_cv["system"] == sys_k)].copy()
        sub4["v_j"] = [float(v_cv4.loc[(r.model, r.workload), "j_per_good_token"]) for r in sub4.itertuples()]
        M[f"StressCvFour{tag_k}Geo"] = f"{(1.0 - geomean(sub4['j_per_good_token']/sub4['v_j']))*100:.1f}" if len(sub4) else "0.0"
        M[f"StressCvFour{tag_k}MinSlo"] = f"{float(sub4['slo_attainment_pct'].min()):.1f}" if len(sub4) else "0.0"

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
            y_lbl = h + sd + 1.4
            if sys == "rift":
                lbl_r = f"{h:.0f}%" if p_cnt == 40 else f"{h:.0f}%*"
                ax_a.text(xc, y_lbl, lbl_r,
                          ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                          color="#1B4F72", rotation=90, zorder=7)
            elif p_cnt < 40:
                dx_lbl = 0.0
                if sys == "distserve":
                    dx_lbl = +0.030  # cleanly clear right edge of taller FuDG+DVFS bar wall
                elif sys == "greenllm":
                    dx_lbl = -0.042  # cleanly clear of adjacent FuDG+DVFS 38 label at 16 GPUs
                elif sys == "fudg_dvfs":
                    dx_lbl = +0.006
                elif sys == "dynamollm":
                    dx_lbl = +0.016
                ax_a.text(xc + dx_lbl, y_lbl, f"{p_cnt}",
                          ha="center", va="bottom", fontsize=5.9, fontweight="bold",
                          color="#922B21", rotation=90, zorder=7)

    ax_a.axvline(3.62, color="#7F8C8D", ls=":", lw=0.85, zorder=3)
    ax_a.text(0.02, 0.97,
              f"Blue %: RiftServe ({M['ScaleRiftSixteenPass']}; *{M['ScaleRiftNvlThreePass']} NVL300; bars: \u00b11\u03c3)\n"
              f"Red #: <40: Grn {M['ScaleGrnMinPass']}, Eco {M['ScaleEcoMinPass']}, FuDG {M['ScaleFuDgMinPass']}\u2013{M['ScaleFuDgMaxPass']}, Dist {M['ScaleDistMinPass']}\u2013{M['ScaleDistMaxPass']}, Dyn {M['ScaleDynMinPass']}\u2013{M['ScaleDynMaxPass']}",
              transform=ax_a.transAxes, fontsize=5.8, color="#1A1A1A", va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="#BFC9CA", lw=0.45, alpha=0.95), zorder=8)

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([c[0] for c in scale_cfgs], fontsize=6.2)
    ax_a.set_xlabel("Cluster Scale & Interconnect Fabric (5-Seed DES)", labelpad=2.0)
    ax_a.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_a.set_xlim(-0.56, 5.78)
    ax_a.set_ylim(0, 61.5)
    ax_a.set_yticks([0, 15, 30, 45, 60])

    # Panel (b): SLO Scale (0.6x-1.5x) & Burst CV (1.0-4.0) grouped comparison
    stress_sys = ["ecoserve", "dynamollm", "distserve", "greenllm", "rift"]
    xg = np.array([0.0, 1.0])
    wb = 0.145
    rows_9b = []
    for s_idx, sys in enumerate(stress_sys):
        st = SYS_STYLE[sys]
        offset = (s_idx - (len(stress_sys) - 1) / 2.0) * wb
        vals = [st_slo[sys][0], st_cv[sys][0]]
        ps   = [f"{st_slo[sys][1]}/{st_slo[sys][2]}", f"{st_cv[sys][1]}/{st_cv[sys][2]}"]
        bars = ax_b.bar(xg + offset, vals, width=wb * 0.90, color=st["color"], hatch=st["hatch"],
                        edgecolor="#222222", lw=0.45, zorder=4)
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            rows_9b.append({"regime": "SLO_Scale" if bi == 0 else "Burst_CV", "system": sys,
                            "iso_sav": round(h, 2), "pass": ps[bi]})
            dx_9b = 0.0
            dy_9b = 1.1
            if bi == 0 and sys == "ecoserve":
                dx_9b = -0.030
            elif bi == 0 and sys == "dynamollm":
                dx_9b = -0.015  # keep 0/6 strictly clear of tall DistServe bar wall on the right
            elif bi == 0 and sys == "greenllm":
                dx_9b = -0.025
                dy_9b = 1.0
            elif bi == 0 and sys == "rift":
                dx_9b = +0.030
                dy_9b = 1.6
            elif bi == 1 and sys == "ecoserve":
                dx_9b = -0.015
            elif bi == 1 and sys == "dynamollm":
                dx_9b = -0.032
                dy_9b = 1.5
            elif bi == 1 and sys == "distserve":
                dx_9b = +0.015
                dy_9b = 0.9
            elif bi == 1 and sys == "greenllm":
                dx_9b = -0.035
                dy_9b = 1.1
            elif bi == 1 and sys == "rift":
                dx_9b = +0.045
                dy_9b = 2.6
            ax_b.text(bar.get_x() + bar.get_width() / 2.0 + dx_9b, max(h, 0.0) + dy_9b, f"{ps[bi]}",
                      ha="center", va="bottom", fontsize=6.0,
                      fontweight="bold" if sys == "rift" else "normal",
                      color="#1B4F72" if sys == "rift" else "#444444", zorder=6)

    pd.DataFrame(rows_9b).to_csv(CSV_EVAL / "fig9b_stress_slo_burst.csv", index=False)

    if not (live_slo and live_cv):
        ax_b.text(0.50, 0.96, "DES Preview (Pending Live Stages 2\u20133)",
                  transform=ax_b.transAxes, ha="center", va="top", fontsize=6.1, fontweight="bold",
                  color="#922B21", bbox=dict(boxstyle="round,pad=0.16", fc="#FDEDEC", ec="#C0392B", lw=0.55), zorder=9)

    ax_b.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(xg)
    slo_tick = ", ".join(f"{v:.1f}\u00d7" for v in slo_vals)
    cv_tick  = ", ".join(f"{v:.1f}" for v in cv_vals)
    ax_b.set_xticklabels([f"SLO Scale\n({slo_tick})", f"Burstiness CV\n({cv_tick})"], fontsize=6.2)
    ax_b.set_xlabel("Stress Regime (5 Live-Aligned; Labels: Pass)", labelpad=2.0)
    ax_b.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_b.set_xlim(-0.54, 1.54)
    ax_b.set_ylim(-4.5, 49.0)
    ax_b.set_yticks([0, 10, 20, 30, 40])

    leg_sys = ["rift", "fudg_dvfs", "greenllm", "distserve", "dynamollm", "nodg_dvfs", "ecoserve"]
    leg_h = [Patch(facecolor=SYS_STYLE[s]["color"], hatch=SYS_STYLE[s]["hatch"],
                   edgecolor="#222222", lw=0.45, label=SYS_STYLE[s]["label"]) for s in leg_sys]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=7, frameon=False, fontsize=6.1, handlelength=1.25, handletextpad=0.3, columnspacing=0.6)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Cluster Scale-Out (16\u2013128 GPUs & Fabrics)"),
        (ax_b, "(b) SLO & Burst Stress" + (" [DES Preview]" if not (live_slo and live_cv) else " (Live 8\u00d7L20)")),
    ], y_fig=0.015)

    fig.savefig(FIG_EVAL / "fig9_eval_scaleout.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)
    return {"live_slo": live_slo, "live_cv": live_cv}


# ===========================================================================
# 5. Evaluation: Ablation & 30-Min Diurnal Timeseries (Fig. 10)
# ===========================================================================
def process_ablation_and_diurnal(M: Dict[str, str]) -> Dict[str, bool]:
    ab_req = ("vllm", "rift", "rift_l1_nodg_pool", "rift_l2_sedg_static", "rift_l3_inst_dvfs_chunk", "fudg_dvfs")
    p_ab, live_ab = resolve_stage_csv(
        "exp5a_aligned_incremental_ablation.csv",
        required_systems=ab_req,
        key_cols=("model", "workload", "rate_rps", "burst_cv"),
        min_complete_cells=4,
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
    dfa["v_slo"] = [float(va.loc[(r.model, r.workload, r.rate_rps, r.burst_cv), "slo_attainment_pct"]) for r in dfa.itertuples()]
    dfa["pass"] = dfa["slo_attainment_pct"] >= 90.0
    dfa["iso"]  = dfa["pass"] & (dfa["v_slo"] >= 90.0)

    has_no_shield = (
        len(ab_complete_keys) > 0
        and len(dfa[dfa["sys_key"] == "rift_no_shield"]) == len(ab_complete_keys)
    )
    ab_order = [
        ("rift_l1_nodg_pool",       "A1:\nNoDG"),
        ("rift_l2_sedg_static",     "A2:\n+SeDG"),
        ("rift_l3_inst_dvfs_chunk", "A3:\n+DVFS"),
    ]
    if has_no_shield:
        ab_order.append(("rift_no_shield", "A4:\nNo-Shield"))
    ab_order.extend([
        ("rift",                    "Full\nRiftServe"),
        ("fudg_dvfs",               "FuDG+\nDVFS"),
    ])
    rows_10a = []
    ab_macro = {
        "rift_l1_nodg_pool": "AbLOne", "rift_l2_sedg_static": "AbLTwo",
        "rift_l3_inst_dvfs_chunk": "AbLThree", "rift_no_shield": "AbLFour",
        "rift": "AbFull", "fudg_dvfs": "AbFuDg",
    }
    # Common-pass key set where Full RiftServe passes (avoids Iso-SLO survivorship bias vs A4)
    rift_pass_keys = {
        (r.model, r.workload, r.rate_rps, r.burst_cv)
        for r in dfa[(dfa["sys_key"] == "rift") & dfa["iso"]].itertuples()
    }
    for s, lbl in ab_order:
        sub = dfa[dfa["sys_key"] == s]
        ok = sub[sub["iso"]]
        sav = (1.0 - geomean(ok["j_per_good_token"] / ok["v_j"])) * 100.0 if len(ok) else 0.0
        mslo = float(sub["slo_attainment_pct"].mean()) if len(sub) else 0.0
        com = sub[[(r.model, r.workload, r.rate_rps, r.burst_cv) in rift_pass_keys for r in sub.itertuples()]]
        com_ok = com[com["iso"]]
        com_sav = (1.0 - geomean(com_ok["j_per_good_token"] / com_ok["v_j"])) * 100.0 if len(com_ok) else 0.0
        rows_10a.append({"system": s, "label": lbl, "iso_sav": sav, "common_sav": com_sav,
                         "mean_slo": mslo, "pass": int(sub["pass"].sum()), "total": len(sub)})
        M[f"{ab_macro[s]}Sav"] = f"{sav:.1f}"
        M[f"{ab_macro[s]}CommonSav"] = f"{com_sav:.1f}"
        M[f"{ab_macro[s]}Slo"] = f"{mslo:.1f}"
        M[f"{ab_macro[s]}Pass"] = f"{int(sub['pass'].sum())}/{len(sub)}"
    if not has_no_shield:
        M["AbLFourSav"] = "0.0"
        M["AbLFourCommonSav"] = "0.0"
        M["AbLFourSlo"] = "0.0"
        M["AbLFourPass"] = "0/0"
    M["AbLOneDeltaAbs"] = f"{abs(float(M['AbLOneSav'])):.1f}"
    M["AbCommonCells"] = str(len(rift_pass_keys))
    r_full_sub = dfa[dfa["sys_key"] == "rift"]
    M["AbFullMinSlo"] = f"{float(r_full_sub['slo_attainment_pct'].min()) if len(r_full_sub) else 0.0:.1f}"
    pd.DataFrame(rows_10a).to_csv(CSV_EVAL / "fig10a_ablation.csv", index=False)

    # Diurnal 30-min summary + timeseries
    dfd = pd.read_csv(p_di).drop_duplicates(subset=["system"], keep="last")
    vd = dfd[dfd["system"] == "vllm"].iloc[0]
    rd = dfd[dfd["system"] == "rift"].iloc[0]
    gd = dfd[dfd["system"] == "greenllm"].iloc[0]
    M["DiurnalRiftSav"] = f"{(1.0 - rd['j_per_good_token']/vd['j_per_good_token'])*100:.1f}"
    M["DiurnalRiftSlo"] = f"{rd['slo_attainment_pct']:.1f}"
    M["DiurnalGrnSav"]  = f"{(1.0 - gd['j_per_good_token']/vd['j_per_good_token'])*100:.1f}"
    M["DiurnalGrnWorse"] = f"{(gd['j_per_good_token']/vd['j_per_good_token'] - 1.0)*100:.1f}"
    M["DiurnalGrnSlo"]  = f"{gd['slo_attainment_pct']:.1f}"

    # Live Stage-5 baseline metrics (exp4_aligned_diurnal_30min.csv) for honest comparison vs DES Preview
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
    if not ts_r_path.exists():
        ts_r_path = sorted(ts_dir.glob("*_rift_timeseries.csv"))[0]
        ts_v_path = sorted(ts_dir.glob("*_vllm_timeseries.csv"))[0]
    ts_r = pd.read_csv(ts_r_path)
    ts_v = pd.read_csv(ts_v_path)
    M["DiurnalMaxParkedSlots"] = str(int(ts_r["n_parked_l1"].max()))
    # 30s rolling mean on a common 1s grid (live timeseries have asynchronous lengths)
    t_end_s = min(1800.0, float(ts_r["elapsed_s"].max()), float(ts_v["elapsed_s"].max()))
    t_grid_s = np.arange(0.0, t_end_s + 1.0, 1.0)
    t_min = t_grid_s / 60.0
    p_r = pd.Series(np.interp(t_grid_s, ts_r["elapsed_s"].values, ts_r["instant_cluster_power_w"].values)).rolling(30, min_periods=1).mean().values
    p_v = pd.Series(np.interp(t_grid_s, ts_v["elapsed_s"].values, ts_v["instant_cluster_power_w"].values)).rolling(30, min_periods=1).mean().values
    l1_slots = pd.Series(np.interp(t_grid_s, ts_r["elapsed_s"].values, ts_r["n_parked_l1"].values)).rolling(30, min_periods=1).mean().values

    # --- Fig. 10 ---
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 1.90))
    fig.subplots_adjust(left=0.068, right=0.925, top=0.815, bottom=0.295, wspace=0.32)

    xa = np.arange(len(rows_10a))
    ab_style_map = {
        "rift_l1_nodg_pool":       ("#85929E", ".."),
        "rift_l2_sedg_static":     ("#5499C7", "//"),
        "rift_l3_inst_dvfs_chunk": ("#16A085", "\\\\"),
        "rift_no_shield":          ("#D68910", "xx"),
        "rift":                    ("#1B4F72", ""),
        "fudg_dvfs":               ("#C0392B", "oo"),
    }
    bar_w_10a = 0.56 if len(rows_10a) >= 6 else 0.58
    lbl_fs_10a = 6.1 if len(rows_10a) >= 6 else 6.2
    for i, r in enumerate(rows_10a):
        col_i, hat_i = ab_style_map[r["system"]]
        ax_a.bar(i, r["iso_sav"], width=bar_w_10a, color=col_i, hatch=hat_i,
                 edgecolor="#222222", lw=0.48, zorder=4)
        # Overlay common-pass diamond marker on A4 when Full passes a subset of cells (transparent against survivorship bias)
        has_diamond = (r["system"] == "rift_no_shield" and r["pass"] > len(rift_pass_keys) and len(rift_pass_keys) > 0)
        if has_diamond:
            ax_a.scatter([i], [r["common_sav"]], marker="D", s=16, color="#922B21", edgecolor="white", lw=0.5, zorder=7)
        y_top = max(r["iso_sav"], r["common_sav"] if has_diamond else 0.0) + (3.2 if has_diamond else 1.2)
        ax_a.text(i, y_top,
                  f"{fmt_signed_minus(r['iso_sav'], '.1f', '%')}\n({r['pass']}/{r['total']})",
                  ha="center", va="bottom", fontsize=lbl_fs_10a,
                  fontweight="bold" if r["system"] == "rift" else "normal",
                  color="#1B4F72" if r["system"] == "rift" else "#222222", zorder=6)

    if not live_ab:
        ax_a.text(0.03, 0.96, f"DES Preview (Stage 4 pending)\nDiamond: A4 3-cell common = {M['AbLFourCommonSav']}%",
                  transform=ax_a.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold",
                  color="#922B21", bbox=dict(boxstyle="round,pad=0.14", fc="#FDEDEC", ec="#C0392B", lw=0.5), zorder=9)

    ax_a.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([r["label"] for r in rows_10a], fontsize=6.2)
    ax_a.set_xlabel("Incremental RiftServe Configuration (Label: Saving & Pass)", labelpad=2.0)
    ax_a.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_a.set_ylim(-2.5, 41.0)
    ax_a.set_yticks([0, 10, 20, 30, 40])

    # Panel (b): 30-Min Diurnal Power & L1 Parking
    ax_b.plot(t_min, p_v, color="#5D6D7E", ls="--", lw=1.35, label="vLLM (W)", zorder=4)
    ax_b.plot(t_min, p_r, color="#1B4F72", ls="-",  lw=1.65, label="RiftServe (W)", zorder=5)
    ax_b.fill_between(t_min, p_r, p_v, where=(p_v >= p_r), color="#D4E6F1", alpha=0.55, zorder=2)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color("#16A085")
    ax_b2.spines["right"].set_linewidth(0.65)
    ax_b2.fill_between(t_min, 0, l1_slots, color="#16A085", alpha=0.22, zorder=1)
    ax_b2.plot(t_min, l1_slots, color="#0E6655", ls=":", lw=1.1, label="L1 Parked", zorder=3)
    ax_b2.set_ylabel("L1 Parked Slots (TP=2)", color="#0E6655", labelpad=2.5)
    ax_b2.tick_params(axis="y", colors="#0E6655", pad=2)
    ax_b2.set_ylim(0, 4.2)
    ax_b2.set_yticks([0, 1, 2, 3])

    if not live_di:
        ax_b.text(0.98, 0.97, "DES Preview (Stage 5)",
                  transform=ax_b.transAxes, ha="right", va="top", fontsize=6.0, fontweight="bold",
                  color="#922B21", bbox=dict(boxstyle="round,pad=0.11", fc="#FDEDEC", ec="#C0392B", lw=0.5), zorder=9)

    ax_b.text(0.02, 0.97, f"RiftServe: \u2212{M['DiurnalRiftSav']}% ({M['DiurnalRiftSlo']}% SLO)",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold", color="#1B4F72",
              bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#A9CCE3", lw=0.5, alpha=0.96), zorder=8)

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xlabel("Diurnal Elapsed Time (min, Qwen2.5-14B TP=2)", labelpad=2.5)
    ax_b.set_ylabel("Cluster GPU Power (W)", labelpad=2.5)
    ax_b.set_xlim(0, 30.0)
    ax_b.set_ylim(0, 2650)
    ax_b.set_yticks([0, 500, 1000, 1500, 2000, 2500])

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 1.01),
                ncol=3, frameon=False, fontsize=6.2, handlelength=1.25, handletextpad=0.30, columnspacing=1.05)

    add_bottom_subcaptions(fig, [
        (ax_a, "(a) Incremental Component Ablation" + (" [DES Preview]" if not live_ab else " (Live 8\u00d7L20)")),
        (ax_b, "(b) 30-Min Diurnal Power & L1 Parking" + (" [DES Preview]" if not live_di else " (Live 8\u00d7L20)")),
    ], y_fig=0.015)

    fig.savefig(FIG_EVAL / "fig10_eval_ablation_diurnal.pdf", format="pdf", bbox_inches=None)
    plt.close(fig)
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
    # Deterministic merge by (_job_tag, model, workload, seed) — distinguish Iso-SLO vs overloaded triggered runs
    key_cols = [c for c in ["_job_tag", "model", "workload", "seed"] if c in dff.columns]
    vf = dff[dff["system"] == "vllm"].set_index(key_cols)
    rf = dff[dff["system"] == "rift"].set_index(key_cols)
    nf = dff[dff["system"] == "rift_no_tp_scale"].set_index(key_cols)
    common_idx = rf.index.intersection(nf.index)
    all_deltas, trig_deltas, iso_trig_deltas, ovl_trig_deltas = [], [], [], []
    ovl_max_slo = 0.0
    for idx in common_idx:
        d = (float(rf.loc[idx, "j_per_good_token"]) / float(nf.loc[idx, "j_per_good_token"]) - 1.0) * 100.0
        all_deltas.append(d)
        if d > 0.01:
            trig_deltas.append(d)
            v_slo = float(vf.loc[idx, "slo_attainment_pct"]) if idx in vf.index else 100.0
            r_slo = float(rf.loc[idx, "slo_attainment_pct"])
            if v_slo >= 90.0 and r_slo >= 90.0:
                iso_trig_deltas.append(d)
            else:
                ovl_trig_deltas.append(d)
                ovl_max_slo = max(ovl_max_slo, v_slo, r_slo)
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


def emit_generated_metrics(M: Dict[str, str]):
    lines = [
        "% Auto-generated by scripts/build_ssot.py — DO NOT EDIT BY HAND.",
        f"% Source active codebase HEAD: {M['CodeGitSha']} (main /root/RIFT HEAD: {M['MainCodeGitSha']})",
        f"% Generated UTC: {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}",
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
        # Escape thousands commas as {,} so integers render without math-mode punctuation space in $...$ AND text mode
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", val):
            val = val.replace(",", "{,}")
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
        n_emitted += 1
    (GEN_DIR / "generated_metrics.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {n_emitted} SSOT macros to {GEN_DIR / 'generated_metrics.tex'}")


def emit_writing_status(M: Dict[str, str], live_info: Dict[str, object], stress_live: Dict[str, bool], ab_live: Dict[str, bool]):
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def inspect_stage_table_row(filename: str, is_live_flag: bool, preview_rows_note: str) -> Tuple[str, str, str]:
        live_p, _, _, _ = _stage_paths(filename)
        if is_live_flag and live_p.exists():
            n_rows = len(pd.read_csv(live_p))
            sha_live = resolve_git_sha_at_path(live_p, M["CodeGitSha"])
            return f"live (`{sha_live}`)", f"{n_rows} live rows", "FINAL_V3 (Live)"
        if live_p.exists() and live_p.stat().st_size > 100:
            df_p = pd.read_csv(live_p)
            syss = sorted(df_p["system"].dropna().astype(str).unique()) if "system" in df_p.columns else []
            non_r = [s for s in syss if s != "rift"]
            sha_live = resolve_git_sha_at_path(live_p, M["MainCodeGitSha"])
            prov = f"live baselines (`{sha_live}`) + `des_preview` plot fallback"
            scope = f"{len(df_p)} partial live rows ({len(non_r)} non-RIFT systems); DES Preview plotted"
            return prov, scope, "INTERIM_LIVE_V3 (partial; DES Preview fallback)"
        return "`des_preview` (pre-`4e96f0e`)", preview_rows_note, "PENDING_LIVE (DES Preview fallback)"

    s2_prov, s2_scope, st_cv = inspect_stage_table_row(
        "exp3b_aligned_burst_cv.csv", stress_live["live_cv"], "48 rows"
    )
    s3_prov, s3_scope, st_slo = inspect_stage_table_row(
        "exp3_aligned_slo_scale.csv", stress_live["live_slo"], "36 rows"
    )
    s4_prov, s4_scope, st_ab = inspect_stage_table_row(
        "exp5a_aligned_incremental_ablation.csv",
        ab_live["live_ab"],
        "32 rows (`rift_no_chunk_cocontrol` dropped from default ablation scripts)",
    )
    st_stress = (
        "FINAL_V3 (Live)"
        if (stress_live["live_cv"] and stress_live["live_slo"])
        else "PENDING_LIVE (DES Preview fallback)"
    )

    # Inspect top-level live Stage 5 (diurnal) even while plotting DES Preview fallback pending unified RIFT
    p_s5_live = V3_DIURNAL_DIR / "exp4_aligned_diurnal_30min.csv"
    if ab_live["live_di"]:
        sha_s5 = resolve_git_sha_at_path(p_s5_live, M["CodeGitSha"])
        s5_prov = f"live (`{sha_s5}`)"
        s5_scope = "6/6 rows + 1,800s live timeseries (Qwen2.5-14B TP2)"
        st_di = "FINAL_V3 (Live)"
    elif p_s5_live.exists() and p_s5_live.stat().st_size > 100:
        df_s5_live = pd.read_csv(p_s5_live).drop_duplicates(subset=["system"], keep="last")
        s5_sys = sorted(df_s5_live["system"].dropna().astype(str).unique()) if "system" in df_s5_live.columns else []
        sha_s5 = resolve_git_sha_at_path(p_s5_live, M["MainCodeGitSha"])
        if "rift" in s5_sys:
            s5_prov = f"live (`{sha_s5}`) + `des_preview` plot fallback"
            s5_scope = f"{len(s5_sys)}/6 live rows ({', '.join(s5_sys)}); awaiting live timeseries"
            st_di = f"INTERIM_LIVE_V3 ({len(s5_sys)}/6 rows, timeseries pending; DES Preview fallback)"
        else:
            s5_prov = f"live baselines (`{sha_s5}`) + `des_preview` plot fallback"
            s5_scope = f"{len(s5_sys)}/6 live baselines ({', '.join(s5_sys)}); DES Preview plotted pending unified RIFT"
            st_di = f"INTERIM_LIVE_V3 ({len(s5_sys)}/6 non-RIFT locked; DES Preview fallback)"
    else:
        s5_prov = "`des_preview` (pre-`4e96f0e`)"
        s5_scope = "6 rows + 1,800s timeseries (Qwen2.5-14B TP2)"
        st_di = "PENDING_LIVE (DES Preview fallback)"

    s1_prov = (
        "`4ee51d9..ee1c97f`"
        if live_info.get("live_stage1_snapshot")
        else f"live (`{resolve_git_sha_at_path(Path(live_info['live_stage1_csv_path']), M['CodeGitSha'])}`)"
    )
    s1_snap_note = (
        f"; pre-`3abaea5` snapshot while unified rerun has "
        f"{live_info['live_stage1_unified_active_curves']}/15 paired & "
        f"{live_info['live_stage1_unified_active_base_curves']}/15 baseline curves in flight"
        if live_info.get("live_stage1_snapshot")
        else ""
    )
    live_tag = (
        "FINAL_V3 (Live 15/15)"
        if live_info["live_stage1_curves"] >= 15
        else (
            f"INTERIM_LIVE_V3 ({live_info['live_stage1_curves']}/15 paired curves, "
            f"{live_info['live_stage1_rows']} paired rows; "
            f"{live_info['live_stage1_baseline_curves']}/15 curves w/ 5/5 non-RIFT baselines locked, "
            f"{live_info['live_stage1_total_rows']} total live rows{s1_snap_note})"
        )
    )

    # Stage 6 (sim2real: live + matched DES) & Stage 7 (mooncake_anchor) live status
    p_s6_live = V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_live.csv"
    p_s6_des_live = V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_des.csv"
    p_s6_prev = (V3_SIM2REAL_DIR / "exp6a_aligned_sim2real_des.csv") if IS_STRUCTURED_ARTIFACTS else (V3_PREV / "exp6a_aligned_sim2real_des.csv")
    if p_s6_live.exists() and p_s6_live.stat().st_size > 200:
        s6_live_rows = len(pd.read_csv(p_s6_live))
        s6_des_rows = len(pd.read_csv(p_s6_des_live)) if (p_s6_des_live.exists() and p_s6_des_live.stat().st_size > 200) else 0
        sha_s6 = resolve_git_sha_at_path(p_s6_live, M["CodeGitSha"])
        s6_prov = f"live (`{sha_s6}`)"
        s6_scope = f"{s6_live_rows} live / {s6_des_rows} DES rows (2/4/8-GPU multi_tenant_mix)"
        st_s6 = "FINAL_V3 (Live)" if (s6_live_rows >= 36 and s6_des_rows >= 36) else f"INTERIM_LIVE_V3 ({s6_live_rows} live rows)"
    elif p_s6_prev.exists():
        s6_rows = len(pd.read_csv(p_s6_prev))
        s6_prov = "`des_preview` (pre-`4e96f0e`)"
        s6_scope = f"{s6_rows} DES preview rows (2/4/8-GPU multi_tenant_mix)"
        st_s6 = "PENDING_LIVE (DES Preview only; not plotted)"
    else:
        s6_prov, s6_scope, st_s6 = "queued", "0 rows", "PENDING_LIVE"

    p_s7_live = V3_RATE_DIR / "exp2b_aligned_mooncake_anchor.csv"
    if p_s7_live.exists() and p_s7_live.stat().st_size > 100:
        df_s7 = pd.read_csv(p_s7_live).drop_duplicates(subset=["system"], keep="last")
        s7_sys = sorted(df_s7["system"].dropna().astype(str).unique()) if "system" in df_s7.columns else []
        sha_s7 = resolve_git_sha_at_path(p_s7_live, M["MainCodeGitSha"])
        s7_prov = f"live baselines (`{sha_s7}`)" if "rift" not in s7_sys else f"live (`{sha_s7}`)"
        s7_scope = f"{len(s7_sys)}/6 rows ({', '.join(s7_sys)})"
        st_s7 = "FINAL_V3 (Live)" if ("rift" in s7_sys and len(s7_sys) >= 6) else f"INTERIM_LIVE_V3 ({len(s7_sys)}/6 non-RIFT locked; pending unified RIFT)"
    else:
        s7_prov, s7_scope, st_s7 = "queued", "0/6 rows (Qwen3-30B mooncake_toolagent)", "PENDING_LIVE"

    code_note = (
        f"`{M['CodeGitSha']}` (Milestone-1b worktree synced to manuscript; main `/root/RIFT` Wave-E checkout at `{M['MainCodeGitSha']}`)"
        if M["CodeGitSha"] != M["MainCodeGitSha"]
        else f"`{M['CodeGitSha']}`"
    )

    md = f"""# RiftServe OSDI '27 Writing & SSOT Sync Status (`WRITING_STATUS.md`)

- **Last SSOT Sync**: `{now_utc}`
- **Tracked Codebase**: {code_note} (`{M['LocTotalFiles']}` core runtime files, `{M['LocTotalRaw']}` raw / `{M['LocTotalNonBlank']}` non-blank LOC)
- **Primary Result Directory**: `{L20_ROOT}` (read-only)
- **Milestone-1b/1c Data Provenance Note**: Design, algorithm, and implementation text is aligned to merged `{M['CodeGitSha']}`; existing 5-seed DES (`4e96f0e`), 3-point gate (`4e96f0e`), and interim Stage-1 paired RIFT rows (`4ee51d9..ee1c97f`) pre-date the latest Milestone-1b/1c fixes and await the unified rerun after Wave E locks all non-RIFT baselines.
- **Scientific Integrity Guards Active**:
  - `C1`: `gate_live_3pt.csv` whole-server RAPL excluded (concurrent CPU DES contamination); clean TP=1 RAPL (`{M['LiveHostPowerMin']}--{M['LiveHostPowerMax']} W`, calibrated DES host model MAPE `{M['DesRaplCalMape']}%` across `{M['DesRaplCalRows']}` clean TP=1 live rows, excluding `{M['DesRaplContamRows']}` contaminated `>395 W` rows; TP=2 diurnal Ray/NCCL polling adds `+{M['DesRaplTpTwoExtraMinW']}--{M['DesRaplTpTwoExtraMaxW']} W`, `{M['DesRaplTpTwoMape']}%` residual under TP=1 fit).
  - `C2`: Both legacy `-1.0` and post-`4a66b7b` `NaN` SLO-infeasible sentinels guarded via `np.isfinite(x) & (x > 0)` with exhaustive 4-way partition assertions (`Mixed Wins`, `PD Energy`, `PD M-Infeas.`, `Both Infeas.`) in `exp1_crossover_*` and `exp1b_interconnect_*`.
  - `C3`: `des_preview/` explicitly tagged as *DES Preview (Pending Live Stages 2--5)* in captions and plots; non-RIFT locked progress for Stages 1, 5, and 7 tracked transparently without contaminating paired RIFT ratios.
  - `C4`: Hard timestamp provenance guard in `build_ssot.py` (`|mtime(profile) - mtime(validation)| <= 3600s`) prevents profile-vs-validation split-brain (`profiles_pre_3abaea5_backup/`).

## Dataset Provenance & 7-Stage Live Campaign Progress

(Stage numbering matches `/root/RIFT/scripts/run_osdi27_v3_aligned_campaign.py` verbatim.)

| Dataset / Artifact | Provenance SHA | Rows / Scope | Status |
| --- | --- | --- | --- |
| Hardware Profiles (`profiles_pre_3abaea5_backup/*_tp*_*.json`) | `v3 (Nov 30 matched)` | 4 models x 9 clock tiers (matched profile+validation; direct `p2p_bench.py` profiles in `profiles/` await unified reruns) | `PRE_FIX_V3 (matched profile+validation)` |
| Planner Overhead (`exp0_env_and_planner_overhead.json`) | `4e96f0e` | 8 GPUs P50/Max N={M['PlannerEightIters']} (`{M['PlannerEightPFiftyUs']}` / `{M['PlannerEightPNinetyFiveUs']} us`), 64 GPUs P50/Max N={M['PlannerSixtyFourIters']} (`{M['PlannerSixtyFourPFiftyMs']}` / `{M['PlannerSixtyFourPNinetyFiveMs']} ms`) | `PRE_FIX_V3 (N>=100 rerun queued)` |
| 2D Crossover & Interconnect (`exp1*`, `exp1b*`) | `4e96f0e` | 4 models x 32 cells x APC/BW | `PRE_FIX_V3` |
| 3-Point Live Gate (`gate_live_3pt.csv`, GPU-only NVML) | `4e96f0e` | 15 rows (`{M['GateRiftPass']}` pass, `{M['GateRiftGpuGeo']}%` GPU GeoMean) | `PRE_FIX_V3 (pending unified rerun)` |
| 5-Seed DES Rate Sweep (`exp2c_des_full_rate_sweep.csv`) | `4e96f0e` | `{M['DesSweepTotalRuns']}` runs (`{M['DesRiftPassCount']}/700`, `{M['DesRiftIsoSav']} +/- {M['DesRiftIsoStd']}%` Iso-SLO) | `PRE_FIX_V3 (pending unified rerun)` |
| 5-Seed Cluster Scale-Out (`exp6_scaleout_*.csv`) | `4e96f0e` | 6 configs x 320 rows (16--128 GPUs + NVLink/RoCE) | `PRE_FIX_V3 (pending unified rerun)` |
| Live Stage 1 Rate-Scale (`exp2_aligned_rate_scale.csv`) | {s1_prov} | `{live_info['live_stage1_rows']}` paired rows / `{live_info['live_stage1_cells']}` cells (`{M['LiveRiftGpuSav']}%` GPU / `{M['LiveRiftWsSav']}%` WS); `{live_info['live_stage1_baseline_rows']}` baseline + `{live_info['live_stage1_rift_rows']}` RIFT = `{live_info['live_stage1_total_rows']}` total live rows (`{live_info['live_stage1_baseline_curves']}/15` curves w/ 5/5 non-RIFT locked) | `{live_tag}` |
| Live Stage 2 Burst CV (`exp3b_aligned_burst_cv.csv`) | {s2_prov} | {s2_scope} | `{st_cv}` |
| Live Stage 3 SLO Scale (`exp3_aligned_slo_scale.csv`) | {s3_prov} | {s3_scope} | `{st_slo}` |
| Live Stage 4 Ablation (`exp5a_aligned_incremental_ablation.csv`) | {s4_prov} | {s4_scope} | `{st_ab}` |
| Live Stage 5 Diurnal 30-min (`exp4_aligned_diurnal_30min.csv`) | {s5_prov} | {s5_scope} | `{st_di}` |
| Live Stage 6 Sim-to-Real (`exp6a_aligned_sim2real_{{live,des}}.csv`) | {s6_prov} | {s6_scope} | `{st_s6}` |
| Live Stage 7 Mooncake Anchor (`exp2b_aligned_mooncake_anchor.csv`) | {s7_prov} | {s7_scope} | `{st_s7}` |
| Sec. 7 Negative Findings (`batch4_regression_final/E,F,G` + `exp7`) | Batch-4 / `osdi27` | TW `{M['NegTwPairedRuns']}` pairs (`{M['NegTwPurePdRuns']}` Pure-PD, `{M['NegTwMixedRuns']}` untriggered; retired), L2 `+{M['NegLTwoIsoWorseMin']}--{M['NegLTwoIsoWorseMax']}%` Iso-SLO (`+{M['NegLTwoOvlDeltaPct']}%` overloaded) | `PRE_FIX_V3` |

## Section, Figure & Table Sync Matrix

| Artifact | File | Status |
| --- | --- | --- |
| HotCRP Abstract | `HOTCRP_ABSTRACT.md` / `body/00-abstract.tex` | `PRE_FIX_V3` (anchored on pre-fix v3 artifacts pending unified reruns) |
| Sec. 1--5, 7--9 | `body/01-introduction.tex` .. `05`, `07`..`09` | `ALIGNED_HEAD` (aligned to `{M['CodeGitSha']}`) |
| Sec. 6 Evaluation | `body/06-evaluation.tex` | `{live_tag}` + `PRE_FIX_V3` DES + `PENDING_LIVE` Stages 2--7 |
| Fig. 1, 2, 5, 6 | `figure/{{01,02,04}}-*/fig{{1,2,5,6}}_*.pdf` | `ALIGNED_HEAD` (aligned to `{M['CodeGitSha']}`) |
| Fig. 3, 4 | `figure/03-motivation/fig{{3,4}}_*.pdf` | `PRE_FIX_V3` (matched `profiles_pre_3abaea5_backup/`) |
| Fig. 7 | `figure/06-evaluation/fig7_eval_live_main.pdf` | `{live_tag}` |
| Fig. 8 | `figure/06-evaluation/fig8_eval_des_ratesweep.pdf` | `PRE_FIX_V3` |
| Fig. 9 | `figure/06-evaluation/fig9_eval_scaleout.pdf` | Panel (a) `PRE_FIX_V3` / Panel (b) Stages 2--3 `{st_stress}` |
| Fig. 10 | `figure/06-evaluation/fig10_eval_ablation_diurnal.pdf` | Panel (a) Stage 4 `{st_ab}` / Panel (b) Stage 5 `{st_di}` |
| Tables 1--4 | `body/04-design.tex`, `body/06-evaluation.tex` | `PRE_FIX_V3` (matched profiles; `N=10`/`N=5` exp0 labeled P50/Max) |
"""
    (ROOT_DIR / "WRITING_STATUS.md").write_text(md)
    print(f"Wrote {ROOT_DIR / 'WRITING_STATUS.md'}")


def main():
    M: Dict[str, str] = {}
    M.update(compute_codebase_stats())
    process_profiles_and_motivation(M)
    live_info = process_exp0_and_live(M)
    process_exp2c(M)
    stress_live = process_scaleout_and_stress(M)
    ab_live = process_ablation_and_diurnal(M)
    process_negative_findings(M)
    emit_generated_metrics(M)
    emit_writing_status(M, live_info, stress_live, ab_live)
    print("SSOT build complete.")


if __name__ == "__main__":
    main()
