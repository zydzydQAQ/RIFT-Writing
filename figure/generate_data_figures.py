#!/usr/bin/env python3
"""Generate all 6 OSDI'27 empirical & evaluation vector PDF data figures for RIFT.

Reads exclusively from real measured/calibrated data under /data/rift-results/osdi27/,
exports clean plotted summary CSVs under figure/{03-motivation,05-evaluation}/origin/data/,
and saves exact 1:1 column-width vector PDFs (7.000 in = 504 pt double-column,
3.333 in = 240 pt single-column) with embedded TrueType Arial fonts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & Typography Setup (OSDI'27 strict Arial 7.0pt / 6.5pt specification)
# ---------------------------------------------------------------------------
DATA_DIR = Path("/data/rift-results/osdi27")
ROOT_DIR = Path("/root/RIFT-Writing")
FIG_MOT = ROOT_DIR / "figure/03-motivation"
FIG_EVAL = ROOT_DIR / "figure/05-evaluation"
CSV_MOT = FIG_MOT / "origin/data"
CSV_EVAL = FIG_EVAL / "origin/data"

CSV_MOT.mkdir(parents=True, exist_ok=True)
CSV_EVAL.mkdir(parents=True, exist_ok=True)

for font_file in [ROOT_DIR / "arial.ttf", ROOT_DIR / "arialbd.ttf"]:
    if font_file.exists():
        font_manager.fontManager.addfont(str(font_file))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:normal",
    "mathtext.bf": "sans:bold",
    "mathtext.default": "rm",
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "axes.labelweight": "normal",
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#444444",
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
    "rift":      {"label": "RIFT",       "color": "#1B4F72", "hatch": "",     "marker": "o", "ls": "-",  "lw": 1.8},
    "vllm":      {"label": "vLLM",       "color": "#5D6D7E", "hatch": "..",   "marker": "s", "ls": "--", "lw": 1.2},
    "distserve": {"label": "DistServe",  "color": "#5499C7", "hatch": "//",   "marker": "^", "ls": ":",  "lw": 1.2},
    "dynamollm": {"label": "DynamoLLM",  "color": "#D68910", "hatch": "\\\\", "marker": "D", "ls": "-.", "lw": 1.2},
    "ecoserve":  {"label": "EcoServe",   "color": "#16A085", "hatch": "xx",   "marker": "v", "ls": "--", "lw": 1.2},
    "greenllm":  {"label": "GreenLLM",   "color": "#7D9B4E", "hatch": "++",   "marker": "P", "ls": "-.", "lw": 1.2},
    "nodg_dvfs": {"label": "NoDG+DVFS",  "color": "#8E44AD", "hatch": "--",   "marker": "X", "ls": ":",  "lw": 1.2},
    "fudg_dvfs": {"label": "FuDG+DVFS",  "color": "#C0392B", "hatch": "oo",   "marker": "*", "ls": "--", "lw": 1.2},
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


def style_axes(ax, grid_axis="y", right_spine=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right_spine)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color="#D5D8DC", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)


def add_aligned_bottom_subcaptions(fig, axes_and_texts, y_fig: float = 0.022):
    """Place (a), (b) bottom sub-captions at exact aligned figure-Y centered under each axes."""
    for ax, text in axes_and_texts:
        pos = ax.get_position()
        xc = 0.5 * (pos.x0 + pos.x1)
        fig.text(
            xc, y_fig, text,
            ha="center", va="bottom",
            fontsize=7.0, fontweight="bold", color="#111111",
        )


def geomean(arr) -> float:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    return float(np.exp(np.mean(np.log(a)))) if len(a) else np.nan


# ===========================================================================
# FIGURE 3: Clock-Coupling Power-Latency Tradeoff & Dense vs. MoE Tax
# ===========================================================================
def generate_fig3():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.05))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.79, bottom=0.27, wspace=0.33)

    # --- Panel (a): Prefill vs. Decode Power-Latency across 9 Clock Tiers ---
    rows_a = []
    series_cfg = [
        ("Llama-3.1-8B-Instruct", "Llama-8B",  "#1B4F72", "#5499C7", "o", "^"),
        ("Qwen3-30B-A3B-FP8",     "Qwen3-30B", "#16A085", "#D68910", "D", "s"),
    ]
    parked_vals = []
    llama_pf_norm = None
    llama_dc_norm = None
    freqs_ref = None

    for mod_id, short, c_pf, c_dc, m_pf, m_dc in series_cfg:
        with open(DATA_DIR / f"profiles/{mod_id}_tp1_raw_samples.json") as f:
            raw = json.load(f)
        parked_vals.append(float(raw["parked_l1_power_w"]))
        pf = pd.DataFrame(raw["prefill_samples"])
        dc = pd.DataFrame(raw["decode_samples"])
        pf_sub = pf[pf["input_tokens"] == 3072].sort_values("freq_mhz")
        dc_sub = dc[(dc["batch_size"] == 16) & (dc["context_tokens"] == 1024)].sort_values("freq_mhz")
        freqs = pf_sub["freq_mhz"].values
        pf_w = pf_sub["power_w"].values
        pf_ms = pf_sub["ttft_s"].values * 1000.0
        dc_w = dc_sub["power_w"].values
        dc_ms = dc_sub["step_s"].values * 1000.0
        pf_norm = pf_ms / pf_ms[-1]
        dc_norm = dc_ms / dc_ms[-1]

        ax_a.plot(freqs, pf_w, color=c_pf, marker=m_pf, markersize=3.1, lw=1.5, ls="-",
                  label=f"{short} Prefill (W)", zorder=5)
        ax_a.plot(freqs, dc_w, color=c_dc, marker=m_dc, markersize=3.1, lw=1.4, ls="--",
                  label=f"{short} Decode (W)", zorder=5)

        if mod_id == "Llama-3.1-8B-Instruct":
            freqs_ref = freqs
            llama_pf_norm = pf_norm
            llama_dc_norm = dc_norm

        for i in range(len(freqs)):
            rows_a.append({
                "model": mod_id,
                "freq_mhz": int(freqs[i]),
                "prefill_L3072_power_w": round(float(pf_w[i]), 2),
                "prefill_L3072_ttft_ms": round(float(pf_ms[i]), 2),
                "prefill_norm_lat": round(float(pf_norm[i]), 3),
                "decode_B16C1024_power_w": round(float(dc_w[i]), 2),
                "decode_B16C1024_step_ms": round(float(dc_ms[i]), 2),
                "decode_norm_lat": round(float(dc_norm[i]), 3),
                "parked_l1_power_w": round(float(raw["parked_l1_power_w"]), 2),
            })

    pd.DataFrame(rows_a).to_csv(CSV_MOT / "fig3a_power_latency_tiers.csv", index=False)

    parked_mean = float(np.mean(parked_vals))
    ax_a.axhline(parked_mean, color="#5D6D7E", ls=":", lw=1.1, zorder=3)
    # Place L1 Parked label cleanly in empty white space below the 37 W line
    ax_a.text(620, 6, f"L1 Parked (~{parked_mean:.0f} W)", fontsize=5.7,
              color="#444444", va="bottom", ha="left", zorder=6)

    # Shade bandwidth-bound decode sweet-spot (1200–2520 MHz)
    ax_a.axvspan(1200, 2520, color="#EBF3FA", alpha=0.55, zorder=1)

    # Right twin axis: Normalized step/prefill latency (Llama-8B)
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color("#8B2635")
    ax_a2.spines["right"].set_linewidth(0.65)
    ax_a2.plot(freqs_ref, llama_pf_norm, color="#C0392B", ls=":", lw=1.25,
               marker="x", markersize=3.0, label="Prefill Lat. (×)", zorder=4)
    ax_a2.plot(freqs_ref, llama_dc_norm, color="#8E44AD", ls="-.", lw=1.25,
               marker="+", markersize=3.4, label="Decode Lat. (×)", zorder=4)
    ax_a2.set_ylabel("Norm. Lat. (× vs. 2.52 GHz)", color="#7B241C", labelpad=3)
    ax_a2.tick_params(axis="y", colors="#7B241C", pad=2)
    ax_a2.set_ylim(0.7, 4.25)
    ax_a2.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax_a2.set_yticklabels(["1×", "2×", "3×", "4×"])

    # Clean annotation placed in pure open upper-middle whitespace (zero curve crossings!)
    ax_a.annotate(
        "2520→1200 MHz:\nDecode −24% W, +10% lat",
        xy=(1200, 206), xytext=(1010, 312),
        fontsize=5.5, color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#A9CCE3", lw=0.6, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.75, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )

    style_axes(ax_a, grid_axis="y", right_spine=False)
    ax_a.set_xlabel("GPU SM Clock Frequency (MHz)", labelpad=2.5)
    ax_a.set_ylabel("Measured GPU Power (W)", labelpad=3)
    ax_a.set_xlim(540, 2600)
    ax_a.set_ylim(0, 395)
    ax_a.set_xticks([600, 900, 1200, 1500, 1800, 2100, 2520])
    ax_a.set_xticklabels(["600", "900", "1200", "1500", "1800", "2100", "2520"])
    ax_a.set_yticks([0, 100, 200, 300, 380])

    h1, lab1 = ax_a.get_legend_handles_labels()
    h2, lab2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(
        h1 + h2, lab1 + lab2,
        loc="lower center", bbox_to_anchor=(0.50, 1.015),
        ncol=3, frameon=False, fontsize=5.75,
        handlelength=1.4, handletextpad=0.32, columnspacing=0.62, labelspacing=0.20,
    )

    # --- Panel (b): Mixed Clock-Coupling Tax (Dense vs. Sparse MoE) ---
    models_b = [
        ("Llama-3.1-8B-Instruct", "Dense"),
        ("Qwen2.5-14B-Instruct",  "Dense"),
        ("Qwen3-30B-A3B-FP8",     "Sparse MoE"),
        ("DeepSeek-V2-Lite-Chat", "Sparse MoE"),
    ]
    rows_b = []
    for mod_id, arch in models_b:
        with open(DATA_DIR / f"profiles/{mod_id}_tp1_profile.json") as f:
            prof = json.load(f)
        with open(DATA_DIR / f"profiles/{mod_id}_tp1_raw_samples.json") as f:
            raw = json.load(f)
        dc = pd.DataFrame(raw["decode_samples"])
        d16 = dc[(dc["batch_size"] == 16) & (dc["context_tokens"] == 1024)].set_index("freq_mhz")
        dp_dec_w = float(d16.loc[2520, "power_w"] - d16.loc[1200, "power_w"])
        dp_dec_pct = dp_dec_w / float(d16.loc[1200, "power_w"]) * 100.0

        df1 = pd.read_csv(DATA_DIR / f"exp1_crossover_{mod_id}_apc0.0.csv")
        df1 = df1[(df1["dvfs_enabled"] == True) & (df1["mixed_energy_j"] > 0) & (df1["pd_energy_j"] > 0)]
        tax_pct = df1["clock_coupling_tax_j"] / df1["mixed_energy_j"] * 100.0
        rows_b.append({
            "model": mod_id,
            "short": MODEL_SHORT[mod_id],
            "arch": arch,
            "mixed_weight_amort": round(float(prof["mixed_weight_amort"]), 3),
            "decode_excess_w_2520_vs_1200": round(dp_dec_w, 1),
            "decode_excess_pct_2520_vs_1200": round(dp_dec_pct, 1),
            "mean_coupling_tax_pct": round(float(tax_pct.mean()), 2),
            "p90_coupling_tax_pct": round(float(np.percentile(tax_pct, 90)), 2),
            "max_coupling_tax_pct": round(float(tax_pct.max()), 2),
            "mean_coupling_tax_j": round(float(df1["clock_coupling_tax_j"].mean()), 2),
        })

    dfb = pd.DataFrame(rows_b)
    dfb.to_csv(CSV_MOT / "fig3b_clock_coupling_tax.csv", index=False)

    x = np.arange(len(dfb))
    w = 0.27
    b1 = ax_b.bar(x - w, dfb["mean_coupling_tax_pct"], width=w, color="#1B4F72",
                  edgecolor="#222222", lw=0.5, label="Mean Coupling Tax (%)", zorder=4)
    b2 = ax_b.bar(x,     dfb["max_coupling_tax_pct"],  width=w, color="#D68910", hatch="\\\\",
                  edgecolor="#222222", lw=0.5, label="Peak Coupling Tax (%)", zorder=4)
    b3 = ax_b.bar(x + w, dfb["decode_excess_pct_2520_vs_1200"], width=w, color="#5499C7", hatch="//",
                  edgecolor="#222222", lw=0.5, label="Decode ΔP (2520 vs 1200)", zorder=4)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}",
                      ha="center", va="bottom", fontsize=5.4, color="#111111")

    ax_b.axvline(1.5, color="#7F8C8D", ls="--", lw=0.85, zorder=3)
    # Raised banners with generous clearance above 39.6 label
    ax_b.text(0.5, 51.8, "Dense (amort 0.27–0.29)", ha="center", va="top",
              fontsize=5.8, fontweight="bold", color="#2C3E50",
              bbox=dict(boxstyle="round,pad=0.16", fc="#F4F6F7", ec="none"))
    ax_b.text(2.5, 51.8, "Sparse MoE (amort 0.00–0.12)", ha="center", va="top",
              fontsize=5.8, fontweight="bold", color="#7B241C",
              bbox=dict(boxstyle="round,pad=0.16", fc="#FDEDEC", ec="none"))

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xlabel("Model Architecture (TP=1, L20)", labelpad=2.5)
    ax_b.set_ylabel("Excess Energy / Power Tax (%)", labelpad=3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(dfb["short"])
    ax_b.set_ylim(0, 54.0)
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015),
        ncol=2, frameon=False, fontsize=5.75,
        handlelength=1.35, handletextpad=0.35, columnspacing=0.8, labelspacing=0.20,
    )

    add_aligned_bottom_subcaptions(fig, [
        (ax_a, "(a) Prefill vs. Decode Power-Latency (9 Tiers)"),
        (ax_b, "(b) Mixed Clock-Coupling Tax (Dense vs. MoE)"),
    ], y_fig=0.025)

    out = FIG_MOT / "fig3_clock_coupling_power.pdf"
    fig.savefig(out, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 4: 2D (L, K) Energy Crossover (APC=0% vs 60%) & Interconnect Exp1b
# ===========================================================================
def generate_fig4():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.05))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.82, bottom=0.27, wspace=0.35)

    # --- Panel (a): 2D (L, K) Energy Advantage & APC Crossover Boundary (Qwen3-30B) ---
    df0 = pd.read_csv(DATA_DIR / "exp1_crossover_Qwen3-30B-A3B-FP8_apc0.0.csv")
    df6 = pd.read_csv(DATA_DIR / "exp1_crossover_Qwen3-30B-A3B-FP8_apc0.60.csv")
    df0 = df0[df0["dvfs_enabled"] == True].copy()
    df6 = df6[df6["dvfs_enabled"] == True].copy()
    df0["adv_pct"] = (df0["mixed_energy_j"] - df0["pd_energy_j"]) / df0["mixed_energy_j"] * 100.0
    df6["adv_pct"] = (df6["mixed_energy_j"] - df6["pd_energy_j"]) / df6["mixed_energy_j"] * 100.0

    exp4a = pd.concat([df0.assign(apc_label="APC=0%"), df6.assign(apc_label="APC=60%")], ignore_index=True)
    exp4a[["apc_label", "input_tokens", "output_tokens", "uncached_input_tokens",
           "mixed_energy_j", "pd_energy_j", "adv_pct", "prefer_pd",
           "clock_coupling_tax_j", "kv_transfer_tax_j"]].to_csv(
        CSV_MOT / "fig4a_crossover_qwen3_apc.csv", index=False
    )

    Ls = sorted(df0["input_tokens"].unique())
    Ks = sorted(df0["output_tokens"].unique())
    Z0 = df0.pivot(index="output_tokens", columns="input_tokens", values="adv_pct").loc[Ks, Ls].values
    Z6 = df6.pivot(index="output_tokens", columns="input_tokens", values="adv_pct").loc[Ks, Ls].values

    cmap = LinearSegmentedColormap.from_list(
        "rift_div", ["#C0392B", "#E8A87C", "#FFFFFF", "#85C1E9", "#1B4F72"], N=256
    )
    im = ax_a.imshow(Z0, origin="lower", aspect="auto", cmap=cmap, vmin=-20.0, vmax=28.0,
                     interpolation="nearest", zorder=1)

    for r in range(len(Ks)):
        for c in range(len(Ls)):
            val = Z0[r, c]
            vi = int(round(val))
            lbl = "0" if vi == 0 else f"{vi:+d}"
            txt_col = "white" if (val > 14.0 or val < -12.0) else "#1A1A1A"
            ax_a.text(c, r, lbl, ha="center", va="center",
                      fontsize=5.2, color=txt_col, zorder=3)

    X_grid, Y_grid = np.meshgrid(np.arange(len(Ls)), np.arange(len(Ks)))
    ax_a.contour(X_grid, Y_grid, Z0, levels=[0.0], colors=["#111111"],
                 linewidths=[1.7], linestyles=["-"], zorder=5)
    ax_a.contour(X_grid, Y_grid, Z6, levels=[0.0], colors=["#C0392B"],
                 linewidths=[1.7], linestyles=["--"], zorder=6)

    # Place region labels & APC shift arrow cleanly on inter-row borders (zero cell-number overlap!)
    ax_a.annotate(
        "", xy=(5.60, 1.50), xytext=(3.65, 1.50),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
        zorder=7,
    )
    ax_a.text(4.78, 2.48, "APC→M", ha="center", va="center", fontsize=5.3,
              fontweight="bold", color="#922B21",
              bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#E6B0AA", lw=0.45, alpha=0.92), zorder=7)
    ax_a.text(1.0, 2.50, "M wins", ha="center", va="center", fontsize=5.6,
              fontweight="bold", color="#78281F",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#E6B0AA", lw=0.45, alpha=0.90), zorder=7)
    ax_a.text(6.5, 0.50, "PD wins", ha="center", va="center", fontsize=5.6,
              fontweight="bold", color="#154360",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#A9CCE3", lw=0.45, alpha=0.90), zorder=7)

    ax_a.set_xticks(np.arange(len(Ls)))
    ax_a.set_xticklabels(["64", "128", "256", "512", "1k", "2k", "4k", "8k"])
    ax_a.set_yticks(np.arange(len(Ks)))
    ax_a.set_yticklabels(["32", "128", "512", "1.5k"])
    ax_a.set_xlabel("Prompt Length L (tokens)", labelpad=2.5)
    ax_a.set_ylabel("Output Length K (tok)", labelpad=2.5)
    ax_a.spines["top"].set_visible(True)
    ax_a.spines["right"].set_visible(True)

    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x1 + 0.008, pos_a.y0, 0.011, pos_a.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("PD Adv. (%)", fontsize=6.0, labelpad=2)
    cb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    cb.set_ticks([-15, 0, 15, 25])

    handles_a = [
        Line2D([0], [0], color="#111111", lw=1.6, ls="-",  label="APC=0% (47% PD)"),
        Line2D([0], [0], color="#C0392B", lw=1.6, ls="--", label="APC=60% (28% PD)"),
    ]
    ax_a.legend(
        handles=handles_a, loc="lower center", bbox_to_anchor=(0.50, 1.015),
        ncol=2, frameon=False, fontsize=5.85, handlelength=1.55, handletextpad=0.35, columnspacing=0.8,
    )

    # --- Panel (b): Interconnect Bandwidth Sensitivity (Exp1b, APC=50%) ---
    models_4 = [
        "Llama-3.1-8B-Instruct",
        "Qwen2.5-14B-Instruct",
        "Qwen3-30B-A3B-FP8",
        "DeepSeek-V2-Lite-Chat",
    ]
    bws = [12.0, 50.0, 300.0]
    bw_meta = {
        12.0:  ("12 GB/s (100G RoCE)",  "#5499C7", "//"),
        50.0:  ("50 GB/s (PCIe Gen4/5)", "#D68910", "\\\\"),
        300.0: ("300 GB/s (NVLink)",    "#1B4F72", ""),
    }

    rows_4b = []
    for m in models_4:
        df = pd.read_csv(DATA_DIR / f"exp1b_interconnect_{m}_apc0.50.csv")
        df_d = df[df["dvfs_enabled"] == True]
        for bw in bws:
            sub = df_d[np.isclose(df_d["kv_bw_gbps"], bw)]
            rows_4b.append({
                "model": m,
                "short": MODEL_SHORT[m],
                "kv_bw_gbps": bw,
                "pd_beneficial_pct": round(float(sub["prefer_pd"].mean() * 100.0), 2),
                "mean_kv_tax_j": round(float(sub["kv_transfer_tax_j"].mean()), 2),
                "mean_clock_tax_j": round(float(sub["clock_coupling_tax_j"].mean()), 2),
            })

    df4b = pd.DataFrame(rows_4b)
    df4b.to_csv(CSV_MOT / "fig4b_interconnect_sensitivity.csv", index=False)

    x = np.arange(len(models_4))
    w = 0.25
    for idx, bw in enumerate(bws):
        lbl, col, hatch = bw_meta[bw]
        vals = [df4b[(df4b["model"] == m) & (df4b["kv_bw_gbps"] == bw)]["pd_beneficial_pct"].iloc[0] for m in models_4]
        bars = ax_b.bar(x + (idx - 1) * w, vals, width=w, color=col, hatch=hatch,
                        edgecolor="#222222", lw=0.5, label=lbl, zorder=4)
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}",
                      ha="center", va="bottom", fontsize=5.5, color="#111111")

    ax_b.axvline(1.5, color="#7F8C8D", ls="--", lw=0.8, zorder=3)
    ax_b.text(0.5, 102.5, "Dense (M-dominated)", ha="center", va="top",
              fontsize=5.8, color="#2C3E50", fontweight="bold")
    ax_b.text(2.5, 102.5, "Sparse MoE (Hybrid/PD)", ha="center", va="top",
              fontsize=5.8, color="#1B4F72", fontweight="bold")

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xlabel("Model (APC = 50%, DVFS Enabled)", labelpad=2.5)
    ax_b.set_ylabel("PD-Beneficial Cells (%)", labelpad=3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([MODEL_SHORT[m] for m in models_4])
    ax_b.set_ylim(0, 106)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015),
        ncol=2, frameon=False, fontsize=5.7,
        handlelength=1.25, handletextpad=0.3, columnspacing=0.65, labelspacing=0.18,
    )

    add_aligned_bottom_subcaptions(fig, [
        (ax_a, "(a) 2D (L, K) Crossover (Qwen3-30B, APC 0%→60%)"),
        (ax_b, "(b) Interconnect Bandwidth Sensitivity (Exp1b)"),
    ], y_fig=0.025)

    out = FIG_MOT / "fig4_crossover_apc.pdf"
    fig.savefig(out, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 7: Live 8xL20 Main Matrix & 3-Point Gate
# ===========================================================================
def generate_fig7():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.35))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.81, bottom=0.27, wspace=0.24)

    df2 = pd.read_csv(DATA_DIR / "exp2_live_main_matrix.csv")
    dfg = pd.read_csv(DATA_DIR / "gate_live_3pt.csv")

    v2 = df2[df2["system"] == "vllm"].set_index(["model", "workload"])
    df2["norm_j_good"] = [
        r.j_per_good_token / v2.loc[(r.model, r.workload), "j_per_good_token"]
        for r in df2.itertuples()
    ]
    df2["slo_pass"] = df2["slo_attainment_pct"] >= 90.0

    # --- Panel (a): 4 Representative Live Cells (all 3 models) + All-12 Iso-SLO GeoMean ---
    sys_order_a = ["vllm", "distserve", "dynamollm", "ecoserve", "greenllm", "rift"]
    cells_a = [
        ("Llama-3.1-8B-Instruct", "sharegpt",         "Llama-8B\nShareGPT"),
        ("DeepSeek-V2-Lite-Chat", "multi_tenant_mix", "DS-V2\nMultiTen"),
        ("DeepSeek-V2-Lite-Chat", "sharegpt",         "DS-V2\nShareGPT"),
        ("Qwen3-30B-A3B-FP8",     "sharegpt",         "Qwen3-30B\nShareGPT"),
    ]

    rows_7a = []
    x_groups = [c[2] for c in cells_a] + ["Iso-SLO\nGeoMean"]
    n_sys = len(sys_order_a)
    x_pos = np.arange(len(x_groups), dtype=float)
    x_pos[-1] += 0.16
    bar_w = 0.132

    for s_idx, sys in enumerate(sys_order_a):
        st = SYS_STYLE[sys]
        offset = (s_idx - (n_sys - 1) / 2.0) * bar_w
        for c_idx, (mod, wl, lbl) in enumerate(cells_a):
            row = df2[(df2["model"] == mod) & (df2["workload"] == wl) & (df2["system"] == sys)].iloc[0]
            val = float(row["norm_j_good"])
            slo = float(row["slo_attainment_pct"])
            passed = slo >= 90.0
            rows_7a.append({
                "group": lbl.replace("\n", " "),
                "model": mod,
                "workload": wl,
                "system": sys,
                "norm_j_good": round(val, 4),
                "slo_attainment_pct": round(slo, 2),
                "slo_pass": passed,
            })
            px = x_pos[c_idx] + offset
            if passed:
                ax_a.bar(px, val, width=bar_w * 0.92, color=st["color"], hatch=st["hatch"],
                         edgecolor="#222222", lw=0.45, zorder=4)
                if sys == "rift":
                    ax_a.text(px, val + 0.025, f"{val:.2f}", ha="center", va="bottom",
                              fontsize=5.3, fontweight="bold", color="#1B4F72", zorder=6)
            else:
                ax_a.plot(px, 0.065, marker="x", color="#C0392B", markersize=4.4,
                          markeredgewidth=1.25, linestyle="None", zorder=6)

        sub_sys = df2[df2["system"] == sys]
        ok = sub_sys[sub_sys["slo_pass"]]
        gm = geomean(ok["norm_j_good"])
        n_pass = int(len(ok))
        rows_7a.append({
            "group": "Iso-SLO GeoMean (12-cell)",
            "model": "ALL",
            "workload": "ALL",
            "system": sys,
            "norm_j_good": round(gm, 4),
            "slo_attainment_pct": round(float(sub_sys["slo_attainment_pct"].mean()), 2),
            "slo_pass": True,
            "pass_cells": f"{n_pass}/12",
        })
        px = x_pos[-1] + offset
        ax_a.bar(px, gm, width=bar_w * 0.92, color=st["color"], hatch=st["hatch"],
                 edgecolor="#222222", lw=0.45, zorder=4)
        if sys == "rift":
            ax_a.text(px, gm + 0.025, f"{gm:.2f}", ha="center", va="bottom",
                      fontsize=5.3, fontweight="bold", color="#1B4F72", zorder=6)

    pd.DataFrame(rows_7a).to_csv(CSV_EVAL / "fig7a_live_norm_energy.csv", index=False)

    ax_a.axhline(1.0, color="#5D6D7E", ls="--", lw=0.85, zorder=3)
    ax_a.axvline(3.58, color="#7F8C8D", ls=":", lw=0.85, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(x_groups, fontsize=5.9)
    ax_a.set_ylabel("Norm. J / Good-Token (vLLM=1.0)", labelpad=2.5)
    ax_a.set_xlabel("Live 8×L20 Workload / Aggregate", labelpad=2.5)
    ax_a.set_ylim(0, 1.18)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # --- Panel (b): Live 8xL20 SLO Attainment (%) across 4 Workloads + 3-Point Gate ---
    wl_order_b = ["agentic_rag_cot", "multi_tenant_mix", "sharegpt", "mooncake_toolagent"]
    wl_labels_b = ["Agentic\nRAG+CoT", "MultiTen\nMix", "ShareGPT\nChat", "Mooncake\nTool", "3-Pt Live\nGate"]
    x_pos_b = np.arange(len(wl_labels_b), dtype=float)
    x_pos_b[-1] += 0.16

    rows_7b = []
    for s_idx, sys in enumerate(sys_order_a):
        st = SYS_STYLE[sys]
        offset = (s_idx - (n_sys - 1) / 2.0) * bar_w
        for w_idx, wl in enumerate(wl_order_b):
            sub = df2[(df2["workload"] == wl) & (df2["system"] == sys)]
            mean_slo = float(sub["slo_attainment_pct"].mean())
            min_slo = float(sub["slo_attainment_pct"].min())
            n_ok = int((sub["slo_attainment_pct"] >= 90.0).sum())
            rows_7b.append({
                "source": "exp2_live_main_matrix",
                "workload": wl,
                "system": sys,
                "mean_slo_pct": round(mean_slo, 2),
                "min_slo_pct": round(min_slo, 2),
                "pass_models": f"{n_ok}/3",
            })
            px = x_pos_b[w_idx] + offset
            ax_b.bar(px, mean_slo, width=bar_w * 0.92, color=st["color"], hatch=st["hatch"],
                     edgecolor="#222222", lw=0.45, zorder=4)
            if mean_slo < 78.0:
                ax_b.text(px, mean_slo + 2.0, f"{mean_slo:.0f}", ha="center", va="bottom",
                          fontsize=4.8, color="#7B241C", fontweight="bold",
                          bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82), zorder=6)

    gate_sys = ["vllm", "ecoserve", "fudg_dvfs", "rift"]
    bw_gate = 0.16
    for g_idx, sys in enumerate(gate_sys):
        st = SYS_STYLE[sys]
        sub = dfg[dfg["system"] == sys]
        mean_slo = float(sub["slo_attainment_pct"].mean())
        min_slo = float(sub["slo_attainment_pct"].min())
        n_ok = int((sub["slo_attainment_pct"] >= 90.0).sum())
        rows_7b.append({
            "source": "gate_live_3pt",
            "workload": "3pt_gate",
            "system": sys,
            "mean_slo_pct": round(mean_slo, 2),
            "min_slo_pct": round(min_slo, 2),
            "pass_models": f"{n_ok}/3",
        })
        offset = (g_idx - (len(gate_sys) - 1) / 2.0) * bw_gate
        px = x_pos_b[-1] + offset
        ax_b.bar(px, mean_slo, width=bw_gate * 0.90, color=st["color"], hatch=st["hatch"],
                 edgecolor="#222222", lw=0.45, zorder=4)
        if mean_slo < 85.0:
            ax_b.text(px, mean_slo + 2.0, f"{mean_slo:.0f}", ha="center", va="bottom",
                      fontsize=4.9, color="#7B241C", fontweight="bold",
                      bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82), zorder=6)
        elif sys == "rift":
            ax_b.text(px, mean_slo + 2.0, f"{mean_slo:.0f}", ha="center", va="bottom",
                      fontsize=5.1, color="#1B4F72", fontweight="bold", zorder=6)

    pd.DataFrame(rows_7b).to_csv(CSV_EVAL / "fig7b_live_slo_and_gate.csv", index=False)

    ax_b.axhline(90.0, color="#C0392B", ls="--", lw=0.95, zorder=5)
    # Place 90% Iso-SLO label cleanly above bars in open top-left whitespace with short pointer
    ax_b.text(0.50, 108.5, "90% Iso-SLO Threshold (---)", fontsize=5.6, color="#C0392B",
              fontweight="bold", va="center", ha="center", transform=ax_b.get_xaxis_transform() if False else ax_b.transData,
              zorder=6)
    # Use axes-fraction X, data Y so it sits perfectly centered at y=109 above all 100% bars!
    ax_b.texts[-1].remove()
    ax_b.text(0.50, 109.0, "Dashed red line: 90% Iso-SLO eligibility threshold",
              transform=ax_b.get_yaxis_transform(), fontsize=5.5, color="#C0392B",
              fontweight="bold", va="center", ha="center", zorder=6)

    ax_b.axvline(3.58, color="#7F8C8D", ls=":", lw=0.85, zorder=3)

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(x_pos_b)
    ax_b.set_xticklabels(wl_labels_b, fontsize=5.8)
    ax_b.set_ylabel("Mean SLO Attainment (%)", labelpad=2.5)
    ax_b.set_xlabel("Live Workload / 3-Point Gate", labelpad=2.5)
    ax_b.set_ylim(0, 116)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])

    add_aligned_bottom_subcaptions(fig, [
        (ax_a, "(a) Live 8×L20 Normalized J/Good-Token"),
        (ax_b, "(b) Live 8×L20 SLO Attainment & 3-Point Gate"),
    ], y_fig=0.022)

    legend_handles = [
        Patch(facecolor=SYS_STYLE[s]["color"], hatch=SYS_STYLE[s]["hatch"],
              edgecolor="#222222", lw=0.5, label=SYS_STYLE[s]["label"])
        for s in ["vllm", "distserve", "dynamollm", "ecoserve", "greenllm", "fudg_dvfs", "rift"]
    ]
    legend_handles.append(
        Line2D([0], [0], color="#C0392B", marker="x", markersize=4.8, markeredgewidth=1.3,
               ls="None", label="SLO Fail (<90%)")
    )
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=4, frameon=False, fontsize=6.15,
        handlelength=1.45, handletextpad=0.4, columnspacing=1.25, labelspacing=0.25,
    )

    out = FIG_EVAL / "fig7_eval_live_main.pdf"
    fig.savefig(out, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 8: DES 1,120-Run Rate Sweep & Controlled Per-Workload Attribution
# ===========================================================================
def generate_fig8():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.15))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.83, bottom=0.285, wspace=0.22)

    df2c = pd.read_csv(DATA_DIR / "exp2c_des_full_rate_sweep.csv")
    v2c = df2c[df2c["system"] == "vllm"].set_index(["model", "workload", "load_fraction"])
    df2c["v_j"] = [v2c.loc[(r.model, r.workload, r.load_fraction), "j_per_good_token"] for r in df2c.itertuples()]
    df2c["v_slo"] = [v2c.loc[(r.model, r.workload, r.load_fraction), "slo_attainment_pct"] for r in df2c.itertuples()]
    df2c["iso_pass"] = (df2c["slo_attainment_pct"] >= 90.0) & (df2c["v_slo"] >= 90.0)
    df2c["norm_j"] = df2c["j_per_good_token"] / df2c["v_j"]

    # --- Panel (a): Iso-SLO Energy Saving vs. Load Fraction (0.25–1.00) ---
    sys_lines = ["rift", "fudg_dvfs", "greenllm", "nodg_dvfs", "dynamollm", "distserve", "ecoserve"]
    lfs = sorted(df2c["load_fraction"].unique())
    rows_8a = []

    for sys in sys_lines:
        st = SYS_STYLE[sys]
        savs = []
        for lf in lfs:
            sub = df2c[(df2c["load_fraction"] == lf) & (df2c["system"] == sys)]
            ok = sub[sub["iso_pass"]]
            gm = geomean(ok["norm_j"])
            sav = (1.0 - gm) * 100.0 if np.isfinite(gm) else np.nan
            savs.append(sav)
            rows_8a.append({
                "system": sys,
                "load_fraction": lf,
                "iso_slo_saving_pct": round(sav, 2),
                "pass_cells": int(len(ok)),
                "total_cells": int(len(sub)),
            })
        z = 8 if sys == "rift" else 5
        ms = 4.2 if sys == "rift" else 3.4
        ax_a.plot(lfs, savs, color=st["color"], marker=st["marker"], ls=st["ls"],
                  lw=st["lw"], markersize=ms, label=st["label"], zorder=z)
        if sys == "greenllm":
            ax_a.plot(1.0, savs[-1], marker="P", markersize=4.6, mfc="white",
                      mec=st["color"], mew=1.0, zorder=9)
            ax_a.annotate("1/28 pass", xy=(0.985, savs[-1] + 0.6), xytext=(0.82, 29.0),
                          fontsize=5.3, color="#4E662E",
                          arrowprops=dict(arrowstyle="->", color="#7D9B4E", lw=0.7),
                          zorder=9)

    pd.DataFrame(rows_8a).to_csv(CSV_EVAL / "fig8a_des_load_sweep.csv", index=False)

    # Zero-overlap RIFT frontier annotations with crisp pointers into pure whitespace
    rift_map = {r["load_fraction"]: r["iso_slo_saving_pct"] for r in rows_8a if r["system"] == "rift"}
    ax_a.annotate(
        f"RIFT: {rift_map[0.25]:.1f}%", xy=(0.25, rift_map[0.25]), xytext=(0.31, 43.2),
        fontsize=5.6, fontweight="bold", color="#1B4F72", va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.65), zorder=10,
    )
    ax_a.annotate(
        f"{rift_map[0.45] + 1e-6:.1f}%", xy=(0.45, rift_map[0.45]), xytext=(0.51, 36.2),
        fontsize=5.5, fontweight="bold", color="#1B4F72", va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.65), zorder=10,
    )
    ax_a.text(0.65, 17.5, f"{rift_map[0.65]:.1f}%", fontsize=5.5, fontweight="bold",
              color="#1B4F72", ha="center", va="center", zorder=10)

    style_axes(ax_a, grid_axis="y")
    ax_a.set_xlabel("Normalized Load Fraction", labelpad=8.5)
    ax_a.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_a.set_xticks(lfs)
    ax_a.set_xticklabels([f"{v:.2f}" for v in lfs])
    ax_a.set_xlim(0.21, 1.05)
    ax_a.set_ylim(0, 47.5)
    ax_a.set_yticks([0, 10, 20, 30, 40])

    # --- Panel (b): Per-Workload Iso-SLO Energy Saving (GeoMean across 4 Models) ---
    wl_order = [
        "sharegpt", "azure_code", "longbench_ext", "reasoning_cot",
        "agentic_rag_cot", "mooncake_toolagent", "multi_tenant_mix",
    ]
    sys_bars = ["nodg_dvfs", "dynamollm", "ecoserve", "greenllm", "fudg_dvfs", "rift"]
    n_sb = len(sys_bars)
    x_w = np.arange(len(wl_order), dtype=float)
    bw = 0.132
    rows_8b = []

    for s_idx, sys in enumerate(sys_bars):
        st = SYS_STYLE[sys]
        offset = (s_idx - (n_sb - 1) / 2.0) * bw
        vals = []
        for wl in wl_order:
            sub = df2c[(df2c["workload"] == wl) & (df2c["system"] == sys)]
            ok = sub[sub["iso_pass"]]
            gm = geomean(ok["norm_j"])
            sav = (1.0 - gm) * 100.0 if np.isfinite(gm) else 0.0
            vals.append(sav)
            rows_8b.append({
                "workload": wl,
                "short": WORKLOAD_SHORT[wl],
                "system": sys,
                "iso_slo_saving_pct": round(sav, 2),
                "pass_cells": int(len(ok)),
                "total_cells": int(len(sub)),
            })
        bars = ax_b.bar(x_w + offset, vals, width=bw * 0.90, color=st["color"], hatch=st["hatch"],
                        edgecolor="#222222", lw=0.42, zorder=4)
        if sys == "rift":
            for bar in bars:
                h = bar.get_height()
                ax_b.text(bar.get_x() + bar.get_width() * 0.62, h + 1.0, f"{h:.0f}",
                          ha="center", va="bottom", fontsize=5.0, fontweight="bold",
                          color="#1B4F72", zorder=6)

    pd.DataFrame(rows_8b).to_csv(CSV_EVAL / "fig8b_des_per_workload.csv", index=False)

    ax_b.axhline(0.0, color="#444444", lw=0.65, zorder=3)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks(x_w)
    ax_b.set_xticklabels([WORKLOAD_SHORT[w] for w in wl_order], fontsize=5.6, rotation=16, ha="right")
    ax_b.set_xlabel("Workload Trace (GeoMean, 4 Models)", labelpad=1.5)
    ax_b.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_b.set_ylim(-1.5, 45.5)
    ax_b.set_yticks([0, 10, 20, 30, 40])

    add_aligned_bottom_subcaptions(fig, [
        (ax_a, "(a) Iso-SLO Energy Saving vs. Load Fraction"),
        (ax_b, "(b) Per-Workload Iso-SLO Saving & Attribution"),
    ], y_fig=0.022)

    leg_order = ["rift", "fudg_dvfs", "greenllm", "nodg_dvfs", "dynamollm", "distserve", "ecoserve"]
    leg_handles = [
        Line2D([0], [0], color=SYS_STYLE[s]["color"], marker=SYS_STYLE[s]["marker"],
               ls=SYS_STYLE[s]["ls"], lw=SYS_STYLE[s]["lw"], markersize=3.8,
               label=SYS_STYLE[s]["label"])
        for s in leg_order
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=7, frameon=False, fontsize=5.9,
        handlelength=1.45, handletextpad=0.30, columnspacing=0.68,
    )

    out = FIG_EVAL / "fig8_eval_des_ratesweep.pdf"
    fig.savefig(out, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 9: Cluster Scale-Out (16–128 GPUs + RoCE-50G) & Sim-to-Real Alignment
# ===========================================================================
def generate_fig9():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.000, 2.05))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.825, bottom=0.28, wspace=0.24)

    # --- Panel (a): Cluster Scale-Out (16–128 GPUs & 64G RoCE-50G) ---
    scale_files = [
        ("16G\n ",        "exp6_scaleout_16gpu.csv"),
        ("32G\n ",        "exp6_scaleout_32gpu.csv"),
        ("64G\n ",        "exp6_scaleout_64gpu.csv"),
        ("128G\n ",       "exp6_scaleout_128gpu.csv"),
        ("64G\nRoCE-50G", "exp6_scaleout_64gpu_roce50gbps.csv"),
    ]
    sys_scale = ["distserve", "dynamollm", "ecoserve", "greenllm", "fudg_dvfs", "rift"]
    n_ss = len(sys_scale)
    x_s = np.arange(len(scale_files), dtype=float)
    x_s[-1] += 0.16
    bw = 0.132

    rows_9a = []
    sav_matrix = {s: [] for s in sys_scale}
    for cfg_lbl, fn in scale_files:
        df = pd.read_csv(DATA_DIR / fn)
        vdf = df[df["system"] == "vllm"].set_index(["model", "workload"])
        df["v_j"] = [vdf.loc[(r.model, r.workload), "j_per_good_token"] for r in df.itertuples()]
        df["v_slo"] = [vdf.loc[(r.model, r.workload), "slo_attainment_pct"] for r in df.itertuples()]
        for sys in sys_scale:
            sub = df[df["system"] == sys]
            ok = sub[(sub["slo_attainment_pct"] >= 90.0) & (sub["v_slo"] >= 90.0)]
            gm = geomean(ok["j_per_good_token"] / ok["v_j"])
            sav = (1.0 - gm) * 100.0 if np.isfinite(gm) else np.nan
            sav_matrix[sys].append(sav)
            rows_9a.append({
                "cluster_config": cfg_lbl.replace("\n", " ").strip(),
                "system": sys,
                "iso_slo_saving_pct": round(sav, 2),
                "pass_cells": int(len(ok)),
                "total_cells": int(len(sub)),
            })

    pd.DataFrame(rows_9a).to_csv(CSV_EVAL / "fig9a_scaleout_16_128gpu.csv", index=False)

    for s_idx, sys in enumerate(sys_scale):
        st = SYS_STYLE[sys]
        offset = (s_idx - (n_ss - 1) / 2.0) * bw
        bars = ax_a.bar(x_s + offset, sav_matrix[sys], width=bw * 0.92,
                        color=st["color"], hatch=st["hatch"],
                        edgecolor="#222222", lw=0.45, zorder=4)
        if sys == "rift":
            for bar in bars:
                h = bar.get_height()
                ax_a.text(bar.get_x() + bar.get_width() * 0.65, h + 0.75, f"{h:.1f}",
                          ha="center", va="bottom", fontsize=5.2, fontweight="bold",
                          color="#1B4F72", zorder=6)

    ax_a.axvline(3.58, color="#7F8C8D", ls=":", lw=0.85, zorder=3)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_xticks(x_s)
    ax_a.set_xticklabels([c[0] for c in scale_files], fontsize=5.9)
    ax_a.set_xlabel("Cluster Size / Interconnect", labelpad=2.0)
    ax_a.set_ylabel("Iso-SLO Energy Saving (%)", labelpad=2.5)
    ax_a.set_ylim(0, 29.5)
    ax_a.set_yticks([0, 5, 10, 15, 20, 25])

    # --- Panel (b): Multi-Size (2/4/8G DES) & Live 8xL20 Sim-to-Real Alignment ---
    df6s = pd.read_csv(DATA_DIR / "exp6_sim2real_des_2_4_8gpu.csv")
    df2 = pd.read_csv(DATA_DIR / "exp2_live_main_matrix.csv")
    df2c = pd.read_csv(DATA_DIR / "exp2c_des_full_rate_sweep.csv")

    v2 = df2[df2["system"] == "vllm"].set_index(["model", "workload"])
    df2["norm_j"] = [r.j_per_good_token / v2.loc[(r.model, r.workload), "j_per_good_token"] for r in df2.itertuples()]
    v2c = df2c[df2c["system"] == "vllm"].set_index(["model", "workload", "load_fraction"])
    df2c["norm_j"] = [r.j_per_good_token / v2c.loc[(r.model, r.workload, r.load_fraction), "j_per_good_token"] for r in df2c.itertuples()]
    m_all = df2.merge(df2c[np.isclose(df2c["load_fraction"], 0.65)],
                      on=["model", "workload", "system"], suffixes=("_live", "_des"))
    bp = m_all[(m_all["slo_attainment_pct_live"] >= 90.0) & (m_all["slo_attainment_pct_des"] >= 90.0)].copy()
    bp["abs_err_pct"] = np.abs(bp["norm_j_des"] - bp["norm_j_live"]) / bp["norm_j_live"] * 100.0
    mape_all = float(bp["abs_err_pct"].mean())
    r_all = float(np.corrcoef(bp["norm_j_live"], bp["norm_j_des"])[0, 1])
    bp[["model", "workload", "system", "norm_j_live", "norm_j_des",
        "slo_attainment_pct_live", "slo_attainment_pct_des", "abs_err_pct"]].to_csv(
        CSV_EVAL / "fig9b_sim2real_all12_parity.csv", index=False
    )

    v6 = df6s[df6s["system"] == "vllm"].set_index(["model", "total_gpus"])
    df6s["norm_j"] = [r.j_per_good_token / v6.loc[(r.model, r.total_gpus), "j_per_good_token"] for r in df6s.itertuples()]

    sys_s2r = ["ecoserve", "dynamollm", "distserve", "greenllm", "rift"]
    x_des = np.array([0.0, 1.0, 2.0])
    x_live = 2.88
    rows_9b = []

    for sys in sys_s2r:
        st = SYS_STYLE[sys]
        des_vals = []
        des_slos = []
        for g in [2, 4, 8]:
            sub = df6s[(df6s["total_gpus"] == g) & (df6s["system"] == sys)]
            gm = geomean(sub["norm_j"])
            mslo = float(sub["slo_attainment_pct"].mean())
            des_vals.append(gm)
            des_slos.append(mslo)
            rows_9b.append({
                "regime": f"{g}G_DES",
                "system": sys,
                "norm_j_good": round(gm, 4),
                "mean_slo_pct": round(mslo, 2),
            })

        lsub = df2[(df2["model"].isin(["Llama-3.1-8B-Instruct", "Qwen3-30B-A3B-FP8"])) &
                   (df2["workload"] == "multi_tenant_mix") & (df2["system"] == sys)]
        live_gm = geomean(lsub["norm_j"])
        live_slo = float(lsub["slo_attainment_pct"].mean())
        rows_9b.append({
            "regime": "8G_Live",
            "system": sys,
            "norm_j_good": round(live_gm, 4),
            "mean_slo_pct": round(live_slo, 2),
        })

        z = 8 if sys == "rift" else 5
        ax_b.plot(x_des, des_vals, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=z)
        for xi, yi, si in zip(x_des, des_vals, des_slos):
            mfc = st["color"] if si >= 90.0 else "white"
            ax_b.plot(xi, yi, marker=st["marker"], markersize=4.4 if sys == "rift" else 3.8,
                      mfc=mfc, mec=st["color"], mew=0.95, zorder=z + 1)

        ax_b.plot([x_des[-1], x_live], [des_vals[-1], live_gm],
                  color=st["color"], ls=":", lw=0.9, alpha=0.75, zorder=z - 1)
        ax_b.plot(x_live, live_gm, marker=st["marker"],
                  markersize=5.2 if sys == "rift" else 4.3,
                  mfc=st["color"], mec="#111111", mew=0.65, zorder=z + 2)

    pd.DataFrame(rows_9b).to_csv(CSV_EVAL / "fig9b_sim2real_2_4_8gpu.csv", index=False)

    ax_b.axhline(1.0, color="#5D6D7E", ls="--", lw=0.85, zorder=3)
    ax_b.axvline(2.44, color="#7F8C8D", ls=":", lw=0.85, zorder=3)

    # Clean live anchor value annotations & zero-overlap bottom MAPE box
    ax_b.text(2.98, 0.812, "0.805", fontsize=5.4, fontweight="bold", color="#1B4F72", va="center", ha="left")
    ax_b.text(2.98, 0.770, "0.778", fontsize=5.2, color="#4E662E", va="center", ha="left")
    ax_b.text(
        0.03, 0.04,
        f"All-12 Live vs. DES (n={len(bp)}): MAPE {mape_all:.1f}%, R={r_all:.2f}\n(Hollow marker = mean SLO < 90%)",
        transform=ax_b.transAxes, fontsize=5.25, color="#1A1A1A", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#BFC9CA", lw=0.55, alpha=0.95),
        zorder=10,
    )

    style_axes(ax_b, grid_axis="y")
    ax_b.set_xticks([0.0, 1.0, 2.0, x_live])
    ax_b.set_xticklabels(["2G\n(DES)", "4G\n(DES)", "8G\n(DES)", "8G\n(Live)"], fontsize=5.9)
    ax_b.set_xlim(-0.22, 3.48)
    ax_b.set_ylim(0.62, 1.14)
    ax_b.set_yticks([0.7, 0.8, 0.9, 1.0, 1.1])
    ax_b.set_xlabel("Scale & Sim-to-Real Anchor (MultiTen)", labelpad=2.0)
    ax_b.set_ylabel("Norm. J/Good-Tok (vLLM=1)", labelpad=2.5)

    add_aligned_bottom_subcaptions(fig, [
        (ax_a, "(a) Cluster Scale-Out (16–128 GPUs & RoCE-50G)"),
        (ax_b, "(b) Multi-Size (2/4/8G) & Sim-to-Real Alignment"),
    ], y_fig=0.025)

    leg_order_9 = ["rift", "fudg_dvfs", "greenllm", "dynamollm", "distserve", "ecoserve"]
    leg_handles_9 = [
        Patch(facecolor=SYS_STYLE[s]["color"], hatch=SYS_STYLE[s]["hatch"],
              edgecolor="#222222", lw=0.48, label=SYS_STYLE[s]["label"])
        for s in leg_order_9
    ]
    fig.legend(
        handles=leg_handles_9, loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=6, frameon=False, fontsize=6.0,
        handlelength=1.4, handletextpad=0.35, columnspacing=0.9,
    )

    out = FIG_EVAL / "fig9_eval_scaleout.pdf"
    fig.savefig(out, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {out}")


# ===========================================================================
# FIGURE 10: Live Tier-2 L2 CuMem Sleep TP1 <-> TP2 Resharding (Single-Column)
# ===========================================================================
def generate_fig10():
    with open(DATA_DIR / "exp7_live_l2_tp_bench_14b.json") as f:
        j14 = json.load(f)
    with open(DATA_DIR / "exp7_live_l2_tp_bench_30b_fp8.json") as f:
        j30 = json.load(f)
    with open(DATA_DIR / "profiles/Qwen2.5-14B-Instruct_tp1_profile.json") as f:
        cold_s = float(json.load(f)["off_wake_s"])

    entries = [
        ("Qwen3-30B-A3B\n(FP8, 30.5 GB)", j30),
        ("Qwen2.5-14B\n(BF16, 29.5 GB)",  j14),
    ]
    rows_10 = []
    for lbl, j in entries:
        tot_s = j["drain_s"] + j["redistribute_s"] + j["verify_s"]
        rows_10.append({
            "model_label": lbl.replace("\n", " "),
            "drain_ms": round(j["drain_s"] * 1000.0, 2),
            "redistribute_s": round(j["redistribute_s"], 3),
            "verify_ms": round(j["verify_s"] * 1000.0, 2),
            "total_l2_s": round(tot_s, 3),
            "cold_restart_s": cold_s,
            "speedup_vs_cold_pct": round((1.0 - tot_s / cold_s) * 100.0, 1),
            "measured_energy_kj": round(j["measured_energy_j"] / 1000.0, 2),
            "pinned_h2d_gb": round(j["pinned_h2d_bytes"] / 1e9, 1),
            "weight_checksum": str(j["weight_checksum"]),
        })
    df10 = pd.DataFrame(rows_10)
    df10.to_csv(CSV_EVAL / "fig10_l2_elasticity_tp.csv", index=False)

    fig, ax = plt.subplots(1, 1, figsize=(3.333, 1.95))
    fig.subplots_adjust(left=0.285, right=0.965, top=0.825, bottom=0.22)

    y = np.array([0.0, 1.0])
    h = 0.44

    for idx, r in df10.iterrows():
        drain_s = r["drain_ms"] / 1000.0
        red_s = r["redistribute_s"]
        ver_s = r["verify_ms"] / 1000.0
        tot_s = r["total_l2_s"]

        ax.barh(y[idx], max(drain_s, 0.25), height=h, left=0.0, color="#16A085",
                edgecolor="#222222", lw=0.45, label="Drain" if idx == 0 else None, zorder=4)
        ax.barh(y[idx], red_s, height=h, left=drain_s, color="#1B4F72",
                edgecolor="#222222", lw=0.5, label="Redistribute (H2D/D2H)" if idx == 0 else None, zorder=4)
        ax.barh(y[idx], max(ver_s, 0.28), height=h, left=drain_s + red_s, color="#D68910",
                edgecolor="#222222", lw=0.45, label="Golden Verify" if idx == 0 else None, zorder=4)

        ax.text(red_s * 0.50, y[idx],
                f"H2D/D2H: {red_s:.2f} s\n(Drain {r['drain_ms']:.0f}ms | Verify {r['verify_ms']:.0f}ms)",
                ha="center", va="center", fontsize=5.2, color="white", fontweight="bold", zorder=6)

        # Total latency + measured switching energy cleanly right of bar
        ax.text(tot_s + 0.55, y[idx] + 0.08, f"{tot_s:.2f} s",
                ha="left", va="center", fontsize=6.0, fontweight="bold", color="#1B4F72", zorder=6)
        ax.text(tot_s + 0.55, y[idx] - 0.13, f"{r['measured_energy_kj']:.2f} kJ",
                ha="left", va="center", fontsize=5.7, fontweight="bold", color="#9A6100", zorder=6)

        # Exact geometric savings span from bar end (tot_s) to Cold Restart (28.0 s) above the bar
        sav_pct = r["speedup_vs_cold_pct"]
        y_arr = y[idx] + 0.31
        ax.annotate(
            "", xy=(tot_s + 0.15, y_arr), xytext=(cold_s - 0.15, y_arr),
            arrowprops=dict(arrowstyle="<->", color="#5D6D7E", lw=0.78),
            zorder=5,
        )
        mid_x = 0.5 * (tot_s + cold_s)
        ax.text(mid_x, y_arr + 0.04, f"−{sav_pct:.0f}% vs. cold", ha="center", va="bottom",
                fontsize=5.3, fontweight="bold", color="#2C3E50", zorder=6)

    ax.axvline(cold_s, color="#C0392B", ls="--", lw=1.1, zorder=5)
    ax.text(cold_s + 0.48, 0.50, f"Cold Restart\n({cold_s:.0f} s)",
            rotation=90, va="center", ha="left", fontsize=5.7,
            fontweight="bold", color="#C0392B", zorder=6)

    style_axes(ax, grid_axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels([e[0] for e in entries], fontsize=5.95)
    ax.set_xlabel("Live TP1↔TP2 Resharding Latency (s)", labelpad=2.5)
    ax.set_xlim(0, 31.8)
    ax.set_ylim(-0.44, 1.62)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])

    # Figure-centered top legend spanning the single-column width cleanly
    h_leg, l_leg = ax.get_legend_handles_labels()
    fig.legend(
        h_leg, l_leg, loc="upper center", bbox_to_anchor=(0.51, 0.985),
        ncol=3, frameon=False, fontsize=5.65,
        handlelength=1.15, handletextpad=0.32, columnspacing=0.72,
    )

    out = FIG_EVAL / "fig10_eval_l2_elasticity.pdf"
    fig.savefig(out, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    generate_fig3()
    generate_fig4()
    generate_fig7()
    generate_fig8()
    generate_fig9()
    generate_fig10()
    print("All 6 data figures and summary CSVs generated successfully.")


if __name__ == "__main__":
    main()
