#!/usr/bin/env python3
"""Generate publication-grade vector PDF schematic & architecture diagrams for RIFT (OSDI '27).

Strictly aligned with default codebase HEAD (Power-Aware Selective Disaggregation):
  1. figure/01-introduction/fig1a_paradigms.pdf            (3.335 x 1.54 in, ultra-compact single-column NoDG/FuDG/SeDG schematic)
  2. figure/02-background/fig2_llm_dvfs_background.pdf     (3.335 x 2.24 in, unified Dense/MoE LLM workflow)
  3. figure/04-design/fig5_rift_architecture.pdf           (7.000 x 2.28 in)
  4. figure/04-design/fig6_supervisor_shield.pdf           (3.335 x 2.38 in)
"""

import argparse
import os
from pathlib import Path
from typing import Optional
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fm.fontManager.addfont(os.path.join(ROOT, "scripts", "fonts", "arial.ttf"))
fm.fontManager.addfont(os.path.join(ROOT, "scripts", "fonts", "arialbd.ttf"))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:normal",
    "mathtext.bf": "sans:bold",
    "mathtext.default": "rm",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

# Unified Colorblind & Grayscale-Safe Palette
C_BLUE   = "#1B4F72"
F_BLUE   = "#D4E6F1"
T_BLUE   = "#154360"

C_RED    = "#C0392B"
F_RED    = "#FADBD8"
T_RED    = "#922B21"

C_AMBER  = "#D68910"
F_AMBER  = "#FCF3CF"
T_AMBER  = "#7E5109"

C_TEAL   = "#16A085"
F_TEAL   = "#D1F2EB"
T_TEAL   = "#0E6655"

C_GRAY   = "#5D6D7E"
F_GRAY   = "#EAEDED"
T_GRAY   = "#2C3E50"

C_BORDER = "#B2BABB"
F_PANEL  = "#FAFBFB"
C_INK    = "#1C2833"


def make_canvas(width, height):
    fig = plt.figure(figsize=(width, height), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=0.75, ls="-", r=0.035, z=2):
    pad = min(r, w * 0.25, h * 0.25)
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        max(w - 2 * pad, 1e-4),
        max(h - 2 * pad, 1e-4),
        boxstyle=f"round,pad={pad},rounding_size={pad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, p0, p1, color=C_INK, lw=0.85, style="-|>", ms=5.5, ls="-", rad=0.0, z=5):
    arr = FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=ms, color=color,
        linewidth=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0, shrinkB=0.0, zorder=z,
    )
    ax.add_patch(arr)
    return arr


def find_visio_source(pdf_path: Path) -> Optional[Path]:
    for ext in (".vsdx", ".vsd"):
        cand = pdf_path.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def save_pdf(fig, rel_path, force_draft: bool = False) -> bool:
    out_path = Path(ROOT) / rel_path
    src = find_visio_source(out_path)
    if src is not None and not force_draft and out_path.exists():
        print(f"[LOCKED] Skip overwriting {out_path} (Visio source exists: {src.name})")
        plt.close(fig)
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches=None, pad_inches=0.0, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")
    return True


# ===========================================================================
# Figure 1(a): Serving Paradigms (NoDG, FuDG, SeDG) Schematic (3.335 x 1.54 in)
# Compact single-column Visio (.vsdx) companion to Origin Fig. 1(b) Pareto plot
# ===========================================================================
def build_fig1a(force_draft: bool = False):
    W_FIG, H_FIG = 3.335, 1.54
    fig = plt.figure(figsize=(W_FIG, H_FIG), dpi=300)
    ax_rect = [0.0, 0.102, 1.0, 0.890]
    ax_a = fig.add_axes(ax_rect)
    AW = ax_rect[2] * W_FIG
    AH = ax_rect[3] * H_FIG
    ax_a.set_xlim(0.0, AW)
    ax_a.set_ylim(0.0, AH)
    ax_a.axis("off")

    CAT_STYLE = {
        "nodg": {"color": "#D68910", "fill": "#FFFCF4", "text": "#7E5109"},
        "fudg": {"color": "#16A085", "fill": "#F4FCFA", "text": "#0E6655"},
        "sedg": {"color": "#1B4F72", "fill": "#F2F8FD", "text": "#154360"},
    }
    C_PREFILL = "#F1948A"   # Light coral (high luminance ~0.69 in grayscale)
    C_DECODE = "#2E6B9E"    # Deep steel-blue (low luminance ~0.39 in grayscale)
    C_SCHED_FC = "#FDF2E9"
    C_SCHED_EC = "#9C640C"
    C_MODEL_FC = "#FEF9E7"
    C_MODEL_EC = "#7D6608"
    C_INST_M_FC = "#F2F4F4"
    C_INST_P_FC = "#FDEDEC"
    C_INST_D_FC = "#EBF5FB"

    def draw_kv_block_arrow(ax, x0, x1, yc, label_y=None):
        head_w = min(0.068, (x1 - x0) * 0.36)
        shaft_h = 0.026
        head_h = 0.052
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
        poly = Polygon(pts, closed=True, facecolor="#E5E8E8", edgecolor="#4D5656", linewidth=0.58, zorder=5)
        ax.add_patch(poly)
        ly = label_y if label_y is not None else yc + 0.105
        ax.text(
            0.5 * (x0 + x1), ly, "KVCache\nTransfer",
            ha="center", va="center", fontsize=4.8, color="#2C3E50",
            linespacing=0.98, zorder=6,
        )

    def draw_instance_card(ax, x, y, w, h, title, fc, ec, pattern, stacked=False):
        if stacked:
            for k in (2, 1):
                ox, oy = k * 0.025, k * 0.019
                rbox(ax, x + ox, y + oy, w, h, fc=fc, ec=ec, lw=0.56, r=0.032, z=2 + (2 - k) * 0.2)
        rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.68, r=0.032, z=4)
        ax.text(
            x + 0.5 * w, y + h - 0.048, title,
            ha="center", va="center", fontsize=5.3, fontweight="bold", color=C_INK, zorder=5,
        )
        mx = x + 0.042
        mw = w - 0.084
        my = y + h * 0.430
        mh = 0.088
        ax.add_patch(Rectangle((mx, my), mw, mh, facecolor=C_MODEL_FC, edgecolor=C_MODEL_EC, linewidth=0.54, zorder=5))
        ax.text(
            mx + 0.5 * mw, my + 0.5 * mh, "LLM Model",
            ha="center", va="center", fontsize=4.9, fontweight="bold", color="#5D4037", zorder=6,
        )
        bx = x + 0.042
        bw = w - 0.084
        by = y + 0.032
        bh = 0.080
        n_slots = len(pattern)
        sw = bw / n_slots
        for idx, ch in enumerate(pattern):
            cell_fc = C_PREFILL if ch == "P" else C_DECODE
            ax.add_patch(Rectangle(
                (bx + idx * sw, by), sw, bh,
                facecolor=cell_fc, edgecolor="#1C2833", linewidth=0.38, zorder=5,
            ))

    def draw_scheduler(ax, x, y, w, h, req_label=True, req_len=0.21):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=C_SCHED_FC, edgecolor=C_SCHED_EC, linewidth=0.65, zorder=5))
        ax.text(x + 0.5 * w, y + 0.5 * h, "Scheduler", ha="center", va="center",
                fontsize=5.3, fontweight="bold", color="#5D3A00", zorder=6)
        if req_label:
            rx0 = x - req_len
            ry = y + 0.58 * h
            arrow(ax, (rx0, ry), (x - 0.012, ry), color=C_INK, lw=0.95, ms=3.9, z=6)
            ax.text(0.5 * (rx0 + x - 0.01), y + 0.08 * h, "Reqs", ha="center", va="center",
                    fontsize=4.7, color=C_INK, zorder=6)

    def draw_cat_badge(ax, x, y, text, cat_key, w=0.35, h=0.105):
        cs = CAT_STYLE[cat_key]
        rbox(ax, x, y, w, h, fc=cs["color"], ec=cs["color"], lw=0.45, r=0.022, z=7)
        ax.text(x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center",
                fontsize=5.4, fontweight="bold", color="#FFFFFF", zorder=8)

    # --- Top-Left: NoDG Panel ---
    nodg_x, nodg_y, nodg_w, nodg_h = 0.015, 0.705, 1.155, 0.655
    rbox(ax_a, nodg_x, nodg_y, nodg_w, nodg_h,
         fc=CAT_STYLE["nodg"]["fill"], ec=CAT_STYLE["nodg"]["color"], lw=0.88, r=0.032, z=1)
    draw_cat_badge(ax_a, nodg_x + 0.028, nodg_y + nodg_h - 0.120, "NoDG", "nodg", w=0.335, h=0.102)
    sch1_x, sch1_y, sch1_w, sch1_h = nodg_x + 0.59, nodg_y + 0.512, 0.525, 0.114
    draw_scheduler(ax_a, sch1_x, sch1_y, sch1_w, sch1_h, req_label=True, req_len=0.19)
    c1_x, c1_y, c1_w, c1_h = nodg_x + 0.090, nodg_y + 0.044, 0.865, 0.320
    draw_instance_card(
        ax_a, c1_x, c1_y, c1_w, c1_h, "Instance",
        fc=C_INST_M_FC, ec="#4D5656", pattern="PDPDPDPD", stacked=True,
    )
    s1_bot = (sch1_x + 0.45 * sch1_w, sch1_y)
    for tx, ty in [(c1_x + 0.34 * c1_w, c1_y + c1_h),
                   (c1_x + 0.46 * c1_w + 0.025, c1_y + c1_h + 0.019),
                   (c1_x + 0.58 * c1_w + 0.050, c1_y + c1_h + 0.038)]:
        arrow(ax_a, s1_bot, (tx, ty + 0.005), color=C_INK, lw=0.58, ms=3.2, z=6)
    ax_a.text(nodg_x + 0.960, nodg_y + 0.438, "Round robin", ha="center", va="center",
              fontsize=4.7, color="#4A5568", zorder=6)

    # --- Top-Right: FuDG Panel ---
    fudg_x, fudg_y, fudg_w, fudg_h = 1.215, 0.705, 2.105, 0.655
    rbox(ax_a, fudg_x, fudg_y, fudg_w, fudg_h,
         fc=CAT_STYLE["fudg"]["fill"], ec=CAT_STYLE["fudg"]["color"], lw=0.88, r=0.032, z=1)
    draw_cat_badge(ax_a, fudg_x + 0.028, fudg_y + fudg_h - 0.120, "FuDG", "fudg", w=0.335, h=0.102)
    sch2_x, sch2_y, sch2_w, sch2_h = fudg_x + 0.88, fudg_y + 0.512, 0.545, 0.114
    draw_scheduler(ax_a, sch2_x, sch2_y, sch2_w, sch2_h, req_label=True, req_len=0.22)
    fp_x, fp_y, fp_w, fp_h = fudg_x + 0.052, fudg_y + 0.044, 0.760, 0.320
    fd_x, fd_y, fd_w, fd_h = fudg_x + 1.240, fudg_y + 0.044, 0.760, 0.320
    draw_instance_card(
        ax_a, fp_x, fp_y, fp_w, fp_h, "Prefill Inst.",
        fc=C_INST_P_FC, ec="#922B21", pattern="PPPPPPPP", stacked=True,
    )
    draw_instance_card(
        ax_a, fd_x, fd_y, fd_w, fd_h, "Decode Inst.",
        fc=C_INST_D_FC, ec="#1B4F72", pattern="DDDDDDDD", stacked=True,
    )
    draw_kv_block_arrow(ax_a, fp_x + fp_w + 0.082, fd_x - 0.028, fp_y + 0.128, label_y=fp_y + 0.258)
    s2_bot = (sch2_x + 0.42 * sch2_w, sch2_y)
    for tx, ty in [(fp_x + 0.40 * fp_w, fp_y + fp_h),
                   (fp_x + 0.52 * fp_w + 0.025, fp_y + fp_h + 0.019),
                   (fp_x + 0.64 * fp_w + 0.050, fp_y + fp_h + 0.038)]:
        arrow(ax_a, s2_bot, (tx, ty + 0.005), color=C_INK, lw=0.58, ms=3.2, z=6)
    ax_a.text(fudg_x + 1.26, fudg_y + 0.438, "Round robin", ha="center", va="center",
              fontsize=4.7, color="#4A5568", zorder=6)

    # --- Bottom-Left/Center: SeDG (RiftServe) Panel ---
    sedg_x, sedg_y, sedg_w, sedg_h = 0.015, 0.012, 2.765, 0.655
    rbox(ax_a, sedg_x, sedg_y, sedg_w, sedg_h,
         fc=CAT_STYLE["sedg"]["fill"], ec=CAT_STYLE["sedg"]["color"], lw=1.02, r=0.032, z=1)
    draw_cat_badge(ax_a, sedg_x + 0.028, sedg_y + sedg_h - 0.120, "SeDG (RiftServe)", "sedg", w=0.83, h=0.102)
    sch3_x, sch3_y, sch3_w, sch3_h = sedg_x + 1.20, sedg_y + 0.522, 0.550, 0.112
    draw_scheduler(ax_a, sch3_x, sch3_y, sch3_w, sch3_h, req_label=True, req_len=0.22)
    sp_x, sp_y, sp_w, sp_h = sedg_x + 0.050, sedg_y + 0.125, 0.700, 0.312
    sd_x, sd_y, sd_w, sd_h = sedg_x + 1.075, sedg_y + 0.125, 0.700, 0.312
    sm_x, sm_y, sm_w, sm_h = sedg_x + 2.005, sedg_y + 0.125, 0.700, 0.312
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
    draw_kv_block_arrow(ax_a, sp_x + sp_w + 0.028, sd_x - 0.028, sp_y + 0.118, label_y=sp_y + 0.242)

    s3_bot_l = (sch3_x + 0.30 * sch3_w, sch3_y)
    s3_bot_r = (sch3_x + 0.70 * sch3_w, sch3_y)
    arrow(ax_a, s3_bot_l, (sp_x + 0.50 * sp_w, sp_y + sp_h + 0.005),
          color=C_INK, lw=0.75, ms=3.5, ls="-", z=6)
    arrow(ax_a, s3_bot_r, (sm_x + 0.50 * sm_w, sm_y + sm_h + 0.005),
          color=CAT_STYLE["sedg"]["color"], lw=0.75, ms=3.5, ls="--", z=6)
    ax_a.text(sedg_x + 1.86, sedg_y + 0.580, "Selective routing", ha="left", va="center",
              fontsize=5.1, fontweight="bold", color=CAT_STYLE["sedg"]["text"], zorder=6)
    ax_a.text(sedg_x + 0.52, sedg_y + 0.498, "Cold / long", ha="center", va="center",
              fontsize=4.7, color="#34495E", style="italic", zorder=7)
    ax_a.text(sedg_x + 2.36, sedg_y + 0.504, "Warm / short", ha="center", va="center",
              fontsize=4.7, color=CAT_STYLE["sedg"]["text"], style="italic", zorder=7)

    rail_y = sedg_y + 0.056
    p_cx = sp_x + 0.5 * sp_w
    d_cx = sd_x + 0.5 * sd_w
    m_cx = sm_x + 0.5 * sm_w
    for cx_card in (p_cx, m_cx):
        ax_a.plot([cx_card, cx_card], [rail_y, sp_y - 0.005],
                  color=CAT_STYLE["sedg"]["color"], ls="--", lw=0.68, zorder=5)
    ax_a.plot([d_cx, d_cx], [rail_y + 0.032, sp_y - 0.005],
              color=CAT_STYLE["sedg"]["color"], ls="--", lw=0.68, zorder=5)
    arrow(ax_a, (p_cx, rail_y), (m_cx, rail_y),
          color=CAT_STYLE["sedg"]["color"], lw=0.72, style="<|-|>", ms=3.4, ls="--", z=6)
    ax_a.text(
        d_cx, rail_y, " Elastic role switch (P \u2194 D \u2194 M) ",
        ha="center", va="center", fontsize=5.0, fontweight="bold",
        color=CAT_STYLE["sedg"]["text"],
        bbox=dict(boxstyle="round,pad=0.06", fc=CAT_STYLE["sedg"]["fill"], ec="none"),
        zorder=7,
    )

    # --- Bottom-Right Legend Box inside (a) ---
    lg_x, lg_y, lg_w, lg_h = 2.825, 0.012, 0.495, 0.655
    rbox(ax_a, lg_x, lg_y, lg_w, lg_h, fc="#FAFBFB", ec="#D5D8DC", lw=0.58, r=0.032, z=1)
    ax_a.add_patch(Rectangle((lg_x + 0.045, lg_y + 0.495), 0.120, 0.088,
                             facecolor=C_PREFILL, edgecolor="#1C2833", linewidth=0.48, zorder=4))
    ax_a.text(lg_x + 0.192, lg_y + 0.539, "Prefill", ha="left", va="center",
              fontsize=5.2, fontweight="bold", color=C_INK, zorder=5)
    ax_a.add_patch(Rectangle((lg_x + 0.045, lg_y + 0.352), 0.120, 0.088,
                             facecolor=C_DECODE, edgecolor="#1C2833", linewidth=0.48, zorder=4))
    ax_a.text(lg_x + 0.192, lg_y + 0.396, "Decode", ha="left", va="center",
              fontsize=5.2, fontweight="bold", color=C_INK, zorder=5)
    ax_a.plot([lg_x + 0.045, lg_x + lg_w - 0.045], [lg_y + 0.292, lg_y + 0.292],
              color="#D5D8DC", lw=0.52, zorder=3)
    arrow(ax_a, (lg_x + 0.045, lg_y + 0.200), (lg_x + 0.180, lg_y + 0.200),
          color=C_INK, lw=0.75, ms=3.3, ls="-", z=5)
    ax_a.text(lg_x + 0.200, lg_y + 0.200, "PD\npath", ha="left", va="center",
              fontsize=4.7, color="#2C3E50", linespacing=1.00, zorder=5)
    arrow(ax_a, (lg_x + 0.045, lg_y + 0.078), (lg_x + 0.180, lg_y + 0.078),
          color=CAT_STYLE["sedg"]["color"], lw=0.75, ms=3.3, ls="--", z=5)
    ax_a.text(lg_x + 0.200, lg_y + 0.078, "Mixed\npath", ha="left", va="center",
              fontsize=4.7, color=CAT_STYLE["sedg"]["text"], linespacing=1.00, zorder=5)

    fig.text(
        0.5, 0.012,
        "(a) LLM Serving Paradigms (NoDG, FuDG, SeDG)",
        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111",
    )
    save_pdf(fig, "figure/01-introduction/fig1a_paradigms.pdf", force_draft=force_draft)


# ===========================================================================
# Figure 2: Unified Generative LLM Inference Workflow (Dense & MoE) + Metrics
# Single-column unified diagram without subfigures (3.335 x 2.24 in)
# ===========================================================================
def build_fig2(force_draft: bool = False):
    W, H = 3.335, 2.24
    fig, ax = make_canvas(W, H)

    # -----------------------------------------------------------------------
    # Geometry Constants
    # -----------------------------------------------------------------------
    # Left Single Transformer Layer zoom-in box (outside Prefill Stage)
    zx0, zx1 = 0.025, 1.015
    zw = zx1 - zx0
    zy0, zy1 = 0.050, 2.210
    zh = zy1 - zy0

    # Right workflow columns (3 equal-width stacks + 2 wide KV channels)
    bw = 0.485
    cx0, cx1, cx2 = 1.418, 2.222, 3.032
    cxs = (cx0, cx1, cx2)

    pf_x0, pf_x1 = 1.135, 1.700
    dc_x0, dc_x1 = 1.945, 3.310
    y_st_bot, y_st_top = 0.455, 2.210
    st_h = y_st_top - y_st_bot

    # Block vertical layout inside workflow stacks (even rhythm from Embed to LM Head)
    y_emb, h_emb = 1.500, 0.145
    y_l1,  h_l1  = 1.265, 0.160
    y_dots       = 1.190
    y_ln,  h_ln  = 0.955, 0.160
    y_lm,  h_lm  = 0.720, 0.145
    y_out        = 0.545

    # -----------------------------------------------------------------------
    # Callout Cone & Dashed Lines: Left Zoom Box <-> Single "Layer 1" ONLY
    # -----------------------------------------------------------------------
    l1_left = cx0 - bw / 2.0
    cone_pts = [
        (zx1, zy1 - 0.035),
        (l1_left, y_l1 + h_l1),
        (l1_left, y_l1),
        (zx1, zy0 + 0.035),
    ]
    ax.add_patch(Polygon(cone_pts, closed=True, facecolor=F_AMBER, edgecolor="none", alpha=0.28, zorder=0.5))
    ax.plot([zx1, l1_left], [zy1 - 0.035, y_l1 + h_l1], color=C_AMBER, lw=0.78, ls="--", zorder=2.2)
    ax.plot([zx1, l1_left], [zy0 + 0.035, y_l1], color=C_AMBER, lw=0.78, ls="--", zorder=2.2)

    # -----------------------------------------------------------------------
    # Left Panel: Unified Single Transformer Layer (Dense vs. Sparse MoE)
    # -----------------------------------------------------------------------
    rbox(ax, zx0, zy0, zw, zh, fc="#FFFCF5", ec=C_AMBER, lw=0.92, r=0.035, z=1.5)
    ax.text(0.5 * (zx0 + zx1), 2.132, "Transformer Layer", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=T_AMBER, zorder=5)

    x_sp = 0.562
    x_skip = 0.082
    p_r = 0.050

    # Input arrow into layer
    arrow(ax, (x_sp, 2.045), (x_sp, 1.940), color=C_INK, lw=0.76, ms=3.5, z=4)
    ax.text(x_sp + 0.085, 2.012, "In", ha="left", va="center", fontsize=4.85, fontweight="bold", color=C_INK, zorder=5)

    # Self-Attention (GQA/MLA) + Side-mounted KV Cache R/W pill
    sa_x, sa_w, sa_y, sa_h = 0.145, 0.835, 1.650, 0.285
    rbox(ax, sa_x, sa_y, sa_w, sa_h, fc=F_BLUE, ec=C_BLUE, lw=0.80, r=0.028, z=3)
    ax.text(sa_x + 0.245, sa_y + 0.186, "Self-Attn", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(sa_x + 0.245, sa_y + 0.086, "(GQA / MLA)", ha="center", va="center",
            fontsize=4.70, color=C_INK, zorder=4)

    # Side-mounted KV Cache R/W pill inside Self-Attention block
    kv_x, kv_w, kv_y, kv_h = sa_x + 0.575, 0.232, sa_y + 0.036, sa_h - 0.072
    rbox(ax, kv_x, kv_y, kv_w, kv_h, fc=F_TEAL, ec=C_TEAL, lw=0.70, r=0.020, z=4)
    ax.text(kv_x + kv_w / 2.0, kv_y + 0.145, "KV", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color=T_TEAL, zorder=5)
    ax.text(kv_x + kv_w / 2.0, kv_y + 0.062, "R/W", ha="center", va="center",
            fontsize=4.55, fontweight="bold", color=C_TEAL, zorder=5)
    arrow(ax, (sa_x + 0.482, sa_y + sa_h / 2.0), (kv_x - 0.004, sa_y + sa_h / 2.0),
          color=C_TEAL, lw=0.78, style="<|-|>", ms=3.2, z=5)

    # Residual Add (+) #1
    p1_y = 1.525
    arrow(ax, (x_sp, sa_y), (x_sp, p1_y + p_r + 0.004), color=C_INK, lw=0.76, ms=3.4, z=4)
    ax.add_patch(Circle((x_sp, p1_y), p_r, facecolor="#FFFFFF", edgecolor=C_INK, linewidth=0.76, zorder=5))
    ax.text(x_sp, p1_y - 0.002, "+", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_INK, zorder=6)
    # Skip connection 1 around Self-Attention
    ax.plot([x_sp, x_skip, x_skip], [2.000, 2.000, p1_y], color=C_GRAY, lw=0.68, zorder=3)
    arrow(ax, (x_skip, p1_y), (x_sp - p_r - 0.004, p1_y), color=C_GRAY, lw=0.68, ms=3.3, z=4)

    # Unified FFN / MoE Dashed Container
    ffn_x, ffn_w, ffn_y, ffn_h = 0.145, 0.835, 0.345, 1.035
    arrow(ax, (x_sp, p1_y - p_r), (x_sp, ffn_y + ffn_h + 0.004), color=C_INK, lw=0.76, ms=3.4, z=4)
    rbox(ax, ffn_x, ffn_y, ffn_w, ffn_h, fc="#FFFFFF", ec="#7F8C8D", lw=0.70, ls="--", r=0.028, z=2.5)

    # Top Branch: Dense Full FFN
    dn_x, dn_w, dn_y, dn_h = ffn_x + 0.036, ffn_w - 0.072, 1.065, 0.275
    rbox(ax, dn_x, dn_y, dn_w, dn_h, fc=F_AMBER, ec=C_AMBER, lw=0.78, r=0.024, z=3)
    rbox(ax, dn_x + 0.024, dn_y + 0.068, 0.275, 0.138, fc=C_AMBER, ec=C_AMBER, lw=0.4, r=0.018, z=4)
    ax.text(dn_x + 0.162, dn_y + 0.137, "Dense", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(dn_x + 0.525, dn_y + 0.180, "Full FFN", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=T_AMBER, zorder=5)
    ax.text(dn_x + 0.525, dn_y + 0.082, "(all weights)", ha="center", va="center",
            fontsize=4.55, color=C_INK, zorder=5)

    # Subtle "or" divider
    y_div = 1.005
    ax.plot([ffn_x + 0.065, ffn_x + ffn_w - 0.065], [y_div, y_div], color="#D5D8DC", lw=0.62, ls=":", zorder=3)
    ax.text(ffn_x + ffn_w / 2.0, y_div, "or", ha="center", va="center",
            fontsize=4.75, fontweight="bold", color=C_GRAY,
            bbox=dict(boxstyle="round,pad=0.07", fc="#FFFFFF", ec="none"), zorder=4)

    # Bottom Branch: Sparse MoE (Router -> Top-k Experts)
    mo_x, mo_w, mo_y, mo_h = ffn_x + 0.036, ffn_w - 0.072, 0.382, 0.560
    rbox(ax, mo_x, mo_y, mo_w, mo_h, fc="#F2FBF9", ec=C_TEAL, lw=0.76, r=0.024, z=3)
    # Row 1 inside MoE: MoE badge + Router (Top-k)
    rbox(ax, mo_x + 0.024, mo_y + 0.375, 0.215, 0.142, fc=C_TEAL, ec=C_TEAL, lw=0.4, r=0.018, z=4)
    ax.text(mo_x + 0.132, mo_y + 0.446, "MoE", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color="#FFFFFF", zorder=5)
    rt_x, rt_w, rt_y, rt_h = mo_x + 0.262, 0.476, mo_y + 0.372, 0.148
    rbox(ax, rt_x, rt_y, rt_w, rt_h, fc="#FFFFFF", ec=C_TEAL, lw=0.70, r=0.018, z=4)
    ax.text(rt_x + rt_w / 2.0, rt_y + rt_h / 2.0, "Router (Top-k)", ha="center", va="center",
            fontsize=4.75, fontweight="bold", color=T_TEAL, zorder=5)

    # Row 2 inside MoE: 4 Expert boxes (E1, E3 active; E2, E4 dimmed dashed)
    exp_w, exp_h = 0.155, 0.175
    exp_y = mo_y + 0.042
    exp_xs = [mo_x + 0.034 + i * 0.180 for i in range(4)]
    exp_active = [True, False, True, False]
    bus_y = mo_y + 0.295

    # Routing bus from Router down exclusively to active Top-k experts (E1, E3)
    rt_cx = rt_x + rt_w / 2.0
    bus_x0 = min(exp_xs[0] + exp_w / 2.0, rt_cx)
    bus_x1 = max(exp_xs[2] + exp_w / 2.0, rt_cx)
    ax.plot([rt_cx, rt_cx], [rt_y, bus_y], color=C_TEAL, lw=0.76, zorder=4)
    ax.plot([bus_x0, bus_x1], [bus_y, bus_y], color=C_TEAL, lw=0.76, zorder=4)

    for i, (ex, is_act) in enumerate(zip(exp_xs, exp_active), start=1):
        if is_act:
            rbox(ax, ex, exp_y, exp_w, exp_h, fc=F_TEAL, ec=C_TEAL, lw=0.80, r=0.018, z=4)
            ax.text(ex + exp_w / 2.0, exp_y + exp_h / 2.0, f"E{i}", ha="center", va="center",
                    fontsize=5.15, fontweight="bold", color=T_TEAL, zorder=5)
            arrow(ax, (ex + exp_w / 2.0, bus_y), (ex + exp_w / 2.0, exp_y + exp_h + 0.003),
                  color=C_TEAL, lw=0.76, ms=3.1, z=5)
        else:
            rbox(ax, ex, exp_y, exp_w, exp_h, fc=F_GRAY, ec="#95A5A6", lw=0.64, ls="--", r=0.018, z=4)
            ax.text(ex + exp_w / 2.0, exp_y + exp_h / 2.0, f"E{i}", ha="center", va="center",
                    fontsize=5.05, color="#7F8C8D", zorder=5)

    # Residual Add (+) #2 + Output arrow
    p2_y = 0.220
    arrow(ax, (x_sp, ffn_y), (x_sp, p2_y + p_r + 0.004), color=C_INK, lw=0.76, ms=3.4, z=4)
    ax.add_patch(Circle((x_sp, p2_y), p_r, facecolor="#FFFFFF", edgecolor=C_INK, linewidth=0.76, zorder=5))
    ax.text(x_sp, p2_y - 0.002, "+", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_INK, zorder=6)
    # Skip connection 2 around FFN/MoE container
    ax.plot([x_sp, x_skip, x_skip], [1.430, 1.430, p2_y], color=C_GRAY, lw=0.68, zorder=3)
    arrow(ax, (x_skip, p2_y), (x_sp - p_r - 0.004, p2_y), color=C_GRAY, lw=0.68, ms=3.3, z=4)

    arrow(ax, (x_sp, p2_y - p_r), (x_sp, 0.072), color=C_INK, lw=0.76, ms=3.5, z=4)
    ax.text(x_sp + 0.085, 0.112, "Out", ha="left", va="center", fontsize=4.85, fontweight="bold", color=C_INK, zorder=5)

    # -----------------------------------------------------------------------
    # Right Area: Two-Phase Autoregressive Inference Workflow
    # -----------------------------------------------------------------------
    rbox(ax, pf_x0, y_st_bot, pf_x1 - pf_x0, st_h, fc="#FFF8F6", ec=C_RED, lw=0.80, r=0.032, z=1.5)
    rbox(ax, dc_x0, y_st_bot, dc_x1 - dc_x0, st_h, fc="#F4F9FD", ec=C_BLUE, lw=0.80, r=0.032, z=1.5)

    # Stage Headers + Lightweight Bottleneck Subtitles
    ax.text(cx0, 2.132, "Prefill", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=T_RED, zorder=5)
    ax.text(cx0, 2.036, "(L\u00d7L, Comp.)", ha="center", va="center",
            fontsize=4.65, color=C_RED, zorder=5)

    ax.text(0.5 * (cx1 + cx2), 2.132, "Decoding Stage", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=T_BLUE, zorder=5)
    ax.text(0.5 * (cx1 + cx2), 2.036, "(1 \u00d7 C, Mem-BW-bound)", ha="center", va="center",
            fontsize=4.80, color=C_BLUE, zorder=5)

    # Input tokens above Embed
    ax.text(cx0, 1.835, "\"OSDI '27\nis held in\"", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color=C_INK, linespacing=1.08, zorder=5)
    arrow(ax, (cx0, 1.748), (cx0, y_emb + h_emb + 0.005), color=C_INK, lw=0.70, ms=3.4, z=5)

    ax.text(cx1, 1.800, "\"Baltimore\"", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color=T_RED, zorder=5)
    arrow(ax, (cx1, 1.755), (cx1, y_emb + h_emb + 0.005), color=C_INK, lw=0.70, ms=3.4, z=5)

    ax.text(cx2, 1.800, "\", MD\"", ha="center", va="center",
            fontsize=5.05, fontweight="bold", color=T_BLUE, zorder=5)
    arrow(ax, (cx2, 1.755), (cx2, y_emb + h_emb + 0.005), color=C_INK, lw=0.70, ms=3.4, z=5)

    # Draw the 3 model stacks
    for idx, cx in enumerate(cxs):
        bx = cx - bw / 2.0
        # Embed
        rbox(ax, bx, y_emb, bw, h_emb, fc="#FFFFFF", ec="#7F8C8D", lw=0.66, r=0.024, z=3)
        ax.text(cx, y_emb + h_emb / 2.0, "Embed", ha="center", va="center",
                fontsize=5.25, color=C_INK, zorder=4)
        arrow(ax, (cx, y_emb), (cx, y_l1 + h_l1 + 0.004), color=C_INK, lw=0.66, ms=3.3, z=4)

        # Layer 1 (Prefill col highlighted to match left Transformer Layer zoom box)
        if idx == 0:
            rbox(ax, bx, y_l1, bw, h_l1, fc=F_AMBER, ec=C_AMBER, lw=1.08, r=0.024, z=3.5)
            ax.text(cx, y_l1 + h_l1 / 2.0, "Layer 1", ha="center", va="center",
                    fontsize=5.25, fontweight="bold", color=T_AMBER, zorder=4.5)
        else:
            rbox(ax, bx, y_l1, bw, h_l1, fc="#FEF5E7", ec="#C89D5C", lw=0.66, r=0.024, z=3)
            ax.text(cx, y_l1 + h_l1 / 2.0, "Layer 1", ha="center", va="center",
                    fontsize=5.25, color=C_INK, zorder=4)

        # Ellipsis
        for dy_dot in (0.028, 0.0, -0.028):
            ax.add_patch(Circle((cx, y_dots + dy_dot), 0.009, facecolor=C_GRAY, edgecolor="none", zorder=4))

        # Layer n
        rbox(ax, bx, y_ln, bw, h_ln, fc="#FEF5E7", ec="#C89D5C", lw=0.66, r=0.024, z=3)
        ax.text(cx, y_ln + h_ln / 2.0, "Layer n", ha="center", va="center",
                fontsize=5.25, color=C_INK, zorder=4)
        arrow(ax, (cx, y_ln), (cx, y_lm + h_lm + 0.004), color=C_INK, lw=0.66, ms=3.3, z=4)

        # LM Head
        rbox(ax, bx, y_lm, bw, h_lm, fc="#FFFFFF", ec="#7F8C8D", lw=0.66, r=0.024, z=3)
        ax.text(cx, y_lm + h_lm / 2.0, "LM Head", ha="center", va="center",
                fontsize=5.10, color=C_INK, zorder=4)

    # Single newly generated output tokens below LM Head
    out_specs = [
        (cx0, "\"Baltimore\"", T_RED),
        (cx1, "\", MD\"",       T_BLUE),
        (cx2, "\", USA\"",      T_BLUE),
    ]
    for cx, tok_txt, tc in out_specs:
        arrow(ax, (cx, y_lm), (cx, y_out + 0.048), color=C_INK, lw=0.64, ms=3.2, z=4)
        ax.text(cx, y_out, tok_txt, ha="center", va="center",
                fontsize=4.95, fontweight="bold", color=tc, zorder=5)

    # Subtle continuation ellipsis on the far right of Decode 2
    ax.text(3.268, y_out, "\u2026", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_GRAY, zorder=5)

    # Autoregressive single-token feedback paths (routed cleanly outside KV pills & Decoding border)
    def draw_feedback(x_start, x_stem, x_dst):
        y_top_rail = 1.920
        ax.plot([x_start, x_stem, x_stem, x_dst], [y_out, y_out, y_top_rail, y_top_rail],
                color="#7F8C8D", lw=0.66, zorder=2.6)
        arrow(ax, (x_dst, y_top_rail), (x_dst, 1.845), color="#7F8C8D", lw=0.66, ms=3.3, z=3)

    draw_feedback(cx0 + 0.245, 1.912, cx1)
    draw_feedback(cx1 + 0.155, 2.745, cx2)

    # Per-layer horizontal KV Cache arrows (2-line compact pills: KV / (L) and KV / (L+1))
    def draw_kv(x0, x1, yc, label, pill_cx):
        arrow(ax, (x0, yc), (x1, yc), color=C_TEAL, lw=1.08, ms=4.0, z=5)
        ax.text(
            pill_cx, yc, label, ha="center", va="center",
            fontsize=4.45, fontweight="bold", color=T_TEAL, linespacing=1.02,
            bbox=dict(boxstyle="round,pad=0.10", fc=F_TEAL, ec=C_TEAL, lw=0.52),
            zorder=6,
        )

    for yc_layer in (y_l1 + h_l1 / 2.0, y_ln + h_ln / 2.0):
        draw_kv(cx0 + bw / 2.0 + 0.006, cx1 - bw / 2.0 - 0.006, yc_layer, "KV\n(L)", 1.790)
        draw_kv(cx1 + bw / 2.0 + 0.006, cx2 - bw / 2.0 - 0.006, yc_layer, "KV\n(L+1)", 2.598)

    # -----------------------------------------------------------------------
    # Latency Metric Rulers (strictly under Prefill + Decoding ONLY!)
    # -----------------------------------------------------------------------
    def draw_metric_bar(x0, x1, yc, label, fc, ec, tc, fs=5.15):
        ax.plot([x0, x0], [yc - 0.035, yc + 0.035], color=ec, lw=0.70, zorder=4)
        ax.plot([x1, x1], [yc - 0.035, yc + 0.035], color=ec, lw=0.70, zorder=4)
        arrow(ax, (x0, yc), (x1, yc), color=ec, lw=0.78, style="<|-|>", ms=3.6, z=4)
        ax.text(
            0.5 * (x0 + x1), yc, label, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=tc,
            bbox=dict(boxstyle="round,pad=0.13", fc=fc, ec=ec, lw=0.52),
            zorder=6,
        )

    y_m1 = 0.315
    draw_metric_bar(pf_x0, pf_x1, y_m1, "TTFT", F_RED, C_RED, T_RED, fs=5.20)
    draw_metric_bar(cx1 - bw / 2.0, cx1 + bw / 2.0, y_m1, "TBT", F_BLUE, C_BLUE, T_BLUE, fs=5.10)
    draw_metric_bar(cx2 - bw / 2.0, cx2 + bw / 2.0, y_m1, "TBT", F_BLUE, C_BLUE, T_BLUE, fs=5.10)

    y_m2 = 0.120
    draw_metric_bar(
        pf_x0, dc_x1, y_m2,
        "E2E = TTFT + (K\u22121)\u00b7TPOT",
        "#EEF2F5", C_INK, C_INK, fs=5.20,
    )

    save_pdf(fig, "figure/02-background/fig2_llm_dvfs_background.pdf", force_draft=force_draft)


# ===========================================================================
# Figure 5: End-to-End RIFT Architecture (Double-Column: 7.000 x 2.28 in)
# ===========================================================================
def build_fig5(force_draft: bool = False):
    W, H = 7.000, 2.28
    dy = -0.15
    fig, ax = make_canvas(W, H)

    # Top Data Path: RIFT Proxy -> vLLM V1 Runtime
    ax.plot([1.20, 1.31, 1.31, 6.28], [1.47 + dy, 1.47 + dy, 2.34 + dy, 2.34 + dy], color=C_BLUE, lw=0.95, ls="--", zorder=4)
    arrow(ax, (6.28, 2.34 + dy), (6.28, 2.20 + dy), color=C_BLUE, lw=0.95, ms=5.0, ls="--")
    rbox(ax, 2.02, 2.265 + dy, 3.16, 0.15, fc="#FFFFFF", ec=C_BLUE, lw=0.65, r=0.025, z=5)
    ax.text(3.60, 2.34 + dy, "Data Path: /v1/completions · M / P_ONLY / PD Streaming",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_BLUE, zorder=6)

    # Col 1: Clients + RIFT Proxy
    rbox(ax, 0.04, 1.71 + dy, 1.15, 0.37, fc=F_GRAY, ec=C_GRAY, lw=0.8, r=0.03, z=2)
    ax.text(0.615, 1.96 + dy, "Clients", ha="center", va="center", fontsize=7.1, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(0.615, 1.80 + dy, "/v1/completions", ha="center", va="center", fontsize=6.4, color=C_INK, zorder=4)
    arrow(ax, (0.615, 1.705 + dy), (0.615, 1.56 + dy), color=C_INK, lw=0.85, ms=4.8)

    rbox(ax, 0.04, 0.20 + dy, 1.15, 1.35, fc="#EBF5FB", ec=C_BLUE, lw=0.9, r=0.035, z=2)
    rbox(ax, 0.04, 1.23 + dy, 1.15, 0.32, fc=C_BLUE, ec=C_BLUE, lw=0.9, r=0.03, z=3)
    ax.text(0.615, 1.445 + dy, "RiftServe Proxy", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(0.615, 1.305 + dy, "PdStreamSession", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#D4E6F1", zorder=4)

    for py_i, txt in [(0.925, "16-tok Prefix\nHashing"), (0.59, "M / P_ONLY / PD\nSSE Overlap"), (0.255, "TTFT / TPOT\nTelemetry")]:
        rbox(ax, 0.09, py_i + dy, 1.05, 0.27, fc="#FFFFFF", ec=C_BLUE, lw=0.6, r=0.02, z=3)
        ax.text(0.615, py_i + dy + 0.135, txt, ha="center", va="center", fontsize=6.4, color=C_INK, linespacing=1.12, zorder=4)

    # Seam S1
    arrow(ax, (1.20, 1.32 + dy), (1.39, 1.32 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    arrow(ax, (1.20, 1.00 + dy), (1.39, 1.00 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, 1.21, 1.08 + dy, 0.17, 0.16, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(1.295, 1.16 + dy, "S1", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=7)

    # Col 2: Control Plane + Single-Source C++17 Core
    cx, cw = 1.40, 3.09
    rbox(ax, cx, 0.94 + dy, cw, 1.25, fc="#F4FBF9", ec=C_TEAL, lw=0.95, r=0.035, z=2)
    rbox(ax, cx, 1.97 + dy, cw, 0.22, fc=C_TEAL, ec=C_TEAL, lw=0.9, r=0.03, z=3)
    ax.text(cx + cw / 2, 2.08 + dy, "Control Plane (RiftPolicy)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#FFFFFF", zorder=4)

    mw, mh = 1.45, 0.45
    rbox(ax, cx + 0.06, 1.47 + dy, mw, mh, fc="#FFFFFF", ec=C_TEAL, lw=0.75, r=0.025, z=3)
    ax.text(cx + 0.06 + mw / 2, 1.835 + dy, "Slow Loop (6\u201310 s)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(cx + 0.06 + mw / 2, 1.625 + dy, "PoolPlanner (Discrete B&B)\n+ PlanSupervisor (3 Gates)", ha="center", va="center",
            fontsize=6.4, color=C_INK, linespacing=1.18, zorder=4)

    rbox(ax, cx + 1.58, 1.47 + dy, mw, mh, fc="#FFFFFF", ec=C_AMBER, lw=0.75, r=0.025, z=3)
    ax.text(cx + 1.58 + mw / 2, 1.835 + dy, "Fast Loop (1 Hz)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_AMBER, zorder=4)
    ax.text(cx + 1.58 + mw / 2, 1.625 + dy, "BudgetAwareShield (4-Latch)\nSMDP-DVFS (Optimal Stop)", ha="center", va="center",
            fontsize=6.3, color=C_INK, linespacing=1.18, zorder=4)

    rbox(ax, cx + 0.06, 0.985 + dy, mw, mh, fc="#FFFFFF", ec=C_BLUE, lw=0.75, r=0.025, z=3)
    ax.text(cx + 0.06 + mw / 2, 1.35 + dy, "Microsecond Routing", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(cx + 0.06 + mw / 2, 1.14 + dy, "OnlineScheduler · EP-DCE · SeDG\nPrefixBlockCache · Anti-Herding", ha="center", va="center",
            fontsize=6.4, color=C_INK, linespacing=1.18, zorder=4)

    rbox(ax, cx + 1.58, 0.985 + dy, mw, mh, fc="#FFFFFF", ec=C_GRAY, lw=0.75, r=0.025, z=3)
    ax.text(cx + 1.58 + mw / 2, 1.35 + dy, "Online Adaptation (6 s)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(cx + 1.58 + mw / 2, 1.14 + dy, "ACI Conformal Calibrator\nStratified KM Survival Est.", ha="center", va="center",
            fontsize=6.4, color=C_INK, linespacing=1.18, zorder=4)

    # Seam S2
    for ax_x in [cx + 0.55, cx + 2.54]:
        arrow(ax, (ax_x, 0.935 + dy), (ax_x, 0.77 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, cx + 0.77, 0.78 + dy, 1.55, 0.145, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(cx + 1.545, 0.852 + dy, "S2: pybind11 Single-Source ABI", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=7)

    # C++17 Core (6 modules including PlanSupervisor!)
    rbox(ax, cx, 0.20 + dy, cw, 0.56, fc=F_TEAL, ec=C_TEAL, lw=0.95, r=0.035, z=2)
    ax.text(cx + cw / 2, 0.67 + dy, "Single-Source C++17 Core (rift._core)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=T_TEAL, zorder=4)

    core_specs = [
        ("PerfEnergy\nModel",  0.51),
        ("Pool\nPlanner",      0.43),
        ("Plan\nSupervisor",   0.51),
        ("Online\nScheduler",  0.50),
        ("BudgetAware\nShield", 0.57),
        ("Nvml\nEngine",       0.41),
    ]
    gap = 0.022
    total_w = sum(w for _, w in core_specs) + gap * (len(core_specs) - 1)
    bx = cx + (cw - total_w) / 2
    for label, pw in core_specs:
        rbox(ax, bx, 0.245 + dy, pw, 0.33, fc="#FFFFFF", ec=C_TEAL, lw=0.7, r=0.02, z=3)
        ax.text(bx + pw / 2, 0.41 + dy, label, ha="center", va="center", fontsize=6.1, fontweight="bold", color=C_INK, linespacing=1.12, zorder=4)
        bx += pw + gap

    # Seam S3
    arrow(ax, (4.50, 1.55 + dy), (4.67, 1.55 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    arrow(ax, (4.50, 0.50 + dy), (4.67, 0.50 + dy), color=C_GRAY, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, 4.50, 0.96 + dy, 0.17, 0.16, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(4.585, 1.04 + dy, "S3", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=7)

    # Col 3: Actuator Seam
    ax_c, aw_c = 4.68, 0.81
    rbox(ax, ax_c, 0.20 + dy, aw_c, 1.99, fc=F_PANEL, ec=C_GRAY, lw=0.85, r=0.035, z=2)
    rbox(ax, ax_c, 1.97 + dy, aw_c, 0.22, fc=C_GRAY, ec=C_GRAY, lw=0.85, r=0.03, z=3)
    ax.text(ax_c + aw_c / 2, 2.08 + dy, "Actuator Seam", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF", zorder=4)

    rbox(ax, ax_c + 0.045, 1.03 + dy, aw_c - 0.09, 0.87, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.025, z=3)
    ax.text(ax_c + aw_c / 2, 1.755 + dy, "LiveVllm\nAdapter", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_BLUE, linespacing=1.10, zorder=4)
    ax.text(ax_c + aw_c / 2, 1.32 + dy, "NVML [210,f]\nW Park/Wake\nBoot NCCL\nSoft Drain", ha="center", va="center",
            fontsize=6.4, color=C_INK, linespacing=1.20, zorder=4)

    rbox(ax, ax_c + 0.045, 0.26 + dy, aw_c - 0.09, 0.69, fc=F_GRAY, ec=C_GRAY, lw=0.8, ls="--", r=0.025, z=3)
    ax.text(ax_c + aw_c / 2, 0.765 + dy, "DesQueue\nAdapter", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_GRAY, linespacing=1.10, zorder=4)
    ax.text(ax_c + aw_c / 2, 0.44 + dy, "Parity DES\nDigital Twin\n(1:1 Core)", ha="center", va="center",
            fontsize=6.4, color=T_GRAY, linespacing=1.18, zorder=4)

    arrow(ax, (5.50, 1.82 + dy), (5.60, 1.82 + dy), color=C_BLUE, lw=0.9, ms=4.8)
    arrow(ax, (5.50, 1.21 + dy), (5.60, 1.21 + dy), color=C_BLUE, lw=0.9, ms=4.8)

    # Col 4: vLLM V1 + 4 Physical GPU States
    gx, gw = 5.61, 1.35
    rbox(ax, gx, 0.20 + dy, gw, 1.99, fc=F_PANEL, ec=C_BLUE, lw=0.9, r=0.035, z=2)
    rbox(ax, gx + 0.04, 1.69 + dy, gw - 0.08, 0.45, fc="#EBF5FB", ec=C_BLUE, lw=0.8, r=0.025, z=3)
    ax.text(gx + gw / 2, 2.03 + dy, "vLLM V1 Runtime", ha="center", va="center", fontsize=6.8, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(gx + gw / 2, 1.825 + dy, "RiftV1Scheduler / Worker\nAsync P2pNccl + APC Skip", ha="center", va="center",
            fontsize=6.4, color=C_INK, linespacing=1.16, zorder=4)

    cards = [
        (1.35, 0.28, F_RED,   C_RED,   T_RED,   "-",  "P Pool · Slack $f_P$",          "",                      6.4),
        (0.94, 0.28, F_BLUE,  C_BLUE,  T_BLUE,  "-",  "D Pool · Slack $f_D$",          "",                      6.4),
        (0.59, 0.29, F_AMBER, C_AMBER, T_AMBER, "-",  "M Pool · Slack $f_M$",          "Chunk $c_M$ = 2,048",   6.4),
        (0.24, 0.29, F_GRAY,  C_GRAY,  T_GRAY,  "--", "W · Warm-Standby (L20 / A800)", "35/55 W · 32.9/5.7 ms", 5.5),
    ]
    for cy, ch, fc, ec, tc, ls, l1, l2, fs1 in cards:
        rbox(ax, gx + 0.05, cy + dy, gw - 0.10, ch, fc=fc, ec=ec, lw=0.8, ls=ls, r=0.025, z=3)
        if l2:
            ax.text(gx + gw / 2, cy + dy + ch * 0.69, l1, ha="center", va="center", fontsize=fs1, fontweight="bold", color=tc, zorder=4)
            ax.text(gx + gw / 2, cy + dy + ch * 0.27, l2, ha="center", va="center", fontsize=6.2, color=C_INK, zorder=4)
        else:
            ax.text(gx + gw / 2, cy + dy + ch / 2, l1, ha="center", va="center", fontsize=fs1, fontweight="bold", color=tc, zorder=4)

    arrow(ax, (gx + gw / 2 - 0.25, 1.345 + dy), (gx + gw / 2 - 0.25, 1.225 + dy), color=C_RED, lw=0.95, ms=4.5)
    ax.text(gx + gw / 2 - 0.17, 1.285 + dy, "Async P2P KV", ha="left", va="center", fontsize=6.4, fontweight="bold", color=T_RED, zorder=5)

    save_pdf(fig, "figure/04-design/fig5_rift_architecture.pdf", force_draft=force_draft)


# ===========================================================================
# Figure 6: PlanSupervisor State Machine & 1 Hz Shield Cascade (3.335 x 2.38 in)
# ===========================================================================
def build_fig6(force_draft: bool = False):
    W, H = 3.335, 2.38
    fig, ax = make_canvas(W, H)

    # Panel (a): C++ PlanSupervisor 3-Gate Paradigm Guard
    # Gate 1 (rho_fab >= 0.88) escapes Pure-PD -> Pure-Mixed (NOT 3-Pool Hybrid!).
    # Non-trapping veto arrows from Pure-Mixed point to BOTH Pure-PD and 3-Pool Hybrid.
    ay0, ah0 = 1.29, 1.05
    rbox(ax, 0.03, ay0, W - 0.06, ah0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    rbox(ax, 0.08, ay0 + 0.22, 0.90, 0.33, fc=F_AMBER, ec=C_AMBER, lw=0.85, r=0.03, z=3)
    ax.text(0.53, ay0 + 0.445, "Pure-Mixed", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_AMBER, zorder=4)
    ax.text(0.53, ay0 + 0.295, "$n_M = S - n_W$", ha="center", va="center", fontsize=6.4, color=C_INK, zorder=4)

    rbox(ax, 1.13, ay0 + 0.71, 1.06, 0.30, fc=F_TEAL, ec=C_TEAL, lw=0.85, r=0.03, z=3)
    ax.text(1.66, ay0 + 0.92, "3-Pool Hybrid", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(1.66, ay0 + 0.785, "P + D + M (SeDG)", ha="center", va="center", fontsize=6.4, color=C_INK, zorder=4)

    rbox(ax, 2.34, ay0 + 0.22, 0.91, 0.33, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=3)
    ax.text(2.795, ay0 + 0.445, "Pure-PD", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(2.795, ay0 + 0.295, "$n_P + n_D = S - n_W$", ha="center", va="center", fontsize=6.4, color=C_INK, zorder=4)

    # Pure-Mixed <-> 3-Pool Hybrid: widely separated Gate 3 teal arc (top), Gate 2 red escape (middle), and dashed veto (bottom)
    arrow(ax, (0.20, ay0 + 0.555), (1.12, ay0 + 0.920), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.5, rad=-0.10)
    arrow(ax, (1.12, ay0 + 0.800), (0.50, ay0 + 0.555), color=C_RED, lw=0.85, style="-|>", ms=4.4, rad=0.0)
    arrow(ax, (0.91, ay0 + 0.555), (1.24, ay0 + 0.705), color=C_GRAY, lw=0.85, ls="--", style="-|>", ms=4.4, rad=0.18)
    ax.text(0.44, ay0 + 0.935, "Gate 3: 3% hyst.\n15 s cd · 2/3-strk", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_TEAL, linespacing=1.04, zorder=5)
    # Offset red G2 cleanly above-left of the red H->M arrow so dashed M->H veto arrow is 100% unobscured
    ax.text(0.69, ay0 + 0.705, "G2", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_RED,
            bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.92), zorder=6)

    # Pure-PD <-> 3-Pool Hybrid: Gate 3 symmetric teal (Gate 1 goes Pure-PD -> Pure-Mixed!)
    arrow(ax, (2.86, ay0 + 0.555), (2.20, ay0 + 0.89), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.5, rad=0.18)
    ax.text(2.78, ay0 + 0.89, "Gate 3\n(PD $\\leftrightarrow$ H)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_TEAL, linespacing=1.08, zorder=5)

    # Pure-PD -> Pure-Mixed emergency escape: Gate 2 (KV / batch / ITL) runs before Gate 1 (rho_fab >= 0.88) in C++
    arrow(ax, (2.33, ay0 + 0.470), (0.99, ay0 + 0.470), color=C_RED, lw=1.00, ms=4.6)
    ax.text(1.66, ay0 + 0.585, "Gate 2 (KV/batch/ITL)\nGate 1 ($\\rho_{\\mathrm{fab}}\\geq 0.88$)", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=T_RED, linespacing=1.06, zorder=6)

    # Direct blue Gate 3 Pure-Mixed <-> Pure-PD edge (standard hysteresis transition)
    arrow(ax, (0.99, ay0 + 0.360), (2.33, ay0 + 0.360), color=C_BLUE, lw=0.95, style="<|-|>", ms=4.4)
    ax.text(1.66, ay0 + 0.360, "Gate 3 (M $\\leftrightarrow$ PD)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=T_BLUE,
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.95), zorder=6)

    # Pure-Mixed -> Pure-PD dashed non-trapping veto (paired with M->H dashed veto above)
    arrow(ax, (0.99, ay0 + 0.250), (2.33, ay0 + 0.250), color=C_GRAY, lw=0.88, ls="--", ms=4.4)
    ax.text(W / 2, ay0 + 0.105, "Non-trapping veto (dashed; M\u2192PD/H: \u226555/70% $B_{\\max}$, \u226570/72% KV)", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=T_GRAY, zorder=5)

    ax.text(W / 2, 1.185, "(a) C++ PlanSupervisor 3-Gate Paradigm State Machine",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    # Panel (b): Dual-Timescale Margin Separation & 1 Hz BudgetAwareShield Cascade
    by0, bh0 = 0.165, 0.915
    rbox(ax, 0.03, by0, W - 0.06, bh0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    px0, px1 = 0.80, 3.24
    py0, py1 = by0 + 0.125, by0 + 0.785

    def map_y(val):
        return py0 + (val - 0.62) / (1.04 - 0.62) * (py1 - py0)

    s0, s1, s2, s3, s4 = px0, 1.38, 1.98, 2.58, px1
    ax.add_patch(Rectangle((s0, py0), s1 - s0, py1 - py0, fc="#F4FBF9", ec="none", zorder=1.5))
    ax.add_patch(Rectangle((s1, py0), s2 - s1, py1 - py0, fc="#FEF9E7", ec="none", zorder=1.5))
    ax.add_patch(Rectangle((s2, py0), s3 - s2, py1 - py0, fc="#FDEDEC", ec="none", zorder=1.5))
    ax.add_patch(Rectangle((s3, py0), s4 - s3, py1 - py0, fc="#FADBD8", ec="none", alpha=0.72, zorder=1.5))

    ax.plot([px0, px0], [py0, py1], color=C_INK, lw=0.7, zorder=3)
    ax.plot([px0, px1], [py0, py0], color=C_INK, lw=0.7, zorder=3)
    for sx in [s1, s2, s3]:
        ax.plot([sx, sx], [py0, py1], color=C_BORDER, lw=0.55, ls=":", zorder=2.5)

    y_slo, y_theta, y_sigma = map_y(1.00), map_y(0.90), map_y(0.80)
    ax.plot([px0, px1], [y_slo,   y_slo],   color=C_INK,  lw=0.85, ls="-",  zorder=3)
    ax.plot([px0, px1], [y_theta, y_theta], color=C_RED,  lw=0.8,  ls="--", zorder=3)
    ax.plot([px0, px1], [y_sigma, y_sigma], color=C_TEAL, lw=0.8,  ls="--", zorder=3)

    # Explicit Y-axis quantity label (Normalized Latency = Lat. / SLO, NEVER SLO Attainment!)
    ax.text(0.145, 0.5 * (py0 + py1), "Normalized Latency\n(Lat. / SLO)",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_INK,
            rotation=90, linespacing=1.10, zorder=4)

    ax.text(px0 - 0.035, y_slo,   "SLO 1.0",                 ha="right", va="center", fontsize=6.4, fontweight="bold", color=C_INK,  zorder=4)
    ax.text(px0 - 0.035, y_theta, "$\\mathbf{\\theta}$=0.90", ha="right", va="center", fontsize=6.4, fontweight="bold", color=T_RED,  zorder=4)
    ax.text(px0 - 0.035, y_sigma, "$\\mathbf{\\sigma}$=0.80", ha="right", va="center", fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=4)

    cx_pts = np.array([0.82, 1.08, 1.26, 1.38, 1.68, 1.98, 2.28, 2.58, 2.82, 3.03, 3.20])
    cy_val = np.array([0.79, 0.80, 0.85, 0.91, 0.95, 0.965, 0.94, 0.89, 0.84, 0.805, 0.795])
    ax.plot(cx_pts, map_y(cy_val), color=C_BLUE, lw=1.5, zorder=5)
    ax.scatter([1.38], [map_y(0.91)], s=13, color=C_RED, zorder=6)

    ax.text(px0 + 0.03, py1 + 0.06,
            "1 Hz Shield Cascade (Deadband $\\mathbf{\\theta} - \\mathbf{\\sigma} = \\mathbf{0.10}$)",
            ha="left", va="center", fontsize=6.4, fontweight="bold", color=T_BLUE, zorder=5)

    ax.text(1.06, map_y(0.955), "Burst", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_RED, zorder=5)
    arrow(ax, (1.20, map_y(0.945)), (1.33, map_y(0.916)), color=C_RED, lw=0.75, ms=4.0)

    lbl_y = map_y(0.692)
    stages = [
        ((s0 + s1) / 2, T_TEAL,  "Planner\n6\u201310 s DP"),
        ((s1 + s2) / 2, T_AMBER, "Lv1\n+2 Tiers"),
        ((s2 + s3) / 2, T_RED,   "2-Tick Lv2\n(1-Tick Urg.)"),
        ((s3 + s4) / 2, T_BLUE,  "4-Latch\nDecay"),
    ]
    for sx_c, tc, txt in stages:
        ax.text(sx_c, lbl_y, txt, ha="center", va="center", fontsize=5.9, fontweight="bold", color=tc, linespacing=1.12, zorder=4)

    ax.text(px1, by0 + 0.055, "Time $t$ \u2192", ha="right", va="center", fontsize=6.4, color=T_GRAY, zorder=4)
    ax.text(W / 2, 0.055, "(b) Margin Separation & 1 Hz BudgetAwareShield",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    save_pdf(fig, "figure/04-design/fig6_supervisor_shield.pdf", force_draft=force_draft)


def main():
    parser = argparse.ArgumentParser(description="Generate vector schematic PDFs for RIFT (OSDI '27).")
    parser.add_argument(
        "--force-draft",
        action="store_true",
        default=False,
        help="Overwrite PDFs even if companion Visio (.vsdx/.vsd) source files exist.",
    )
    args = parser.parse_args()
    build_fig1a(force_draft=args.force_draft)
    build_fig2(force_draft=args.force_draft)
    build_fig5(force_draft=args.force_draft)
    build_fig6(force_draft=args.force_draft)
    print("All 4 vector schematic PDFs processed successfully.")


if __name__ == "__main__":
    main()
