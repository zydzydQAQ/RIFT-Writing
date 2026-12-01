#!/usr/bin/env python3
"""Generate publication-grade vector PDF schematic & architecture diagrams for RIFT (OSDI '27).

Strictly aligned with default codebase HEAD (Request-Adaptive GPU Control & Selective Disaggregation):
  1. figure/01-introduction/fig1_intro_paradigm.pdf        (3.335 x 2.02 in)
  2. figure/02-background/fig2_llm_dvfs_background.pdf     (3.335 x 1.88 in)
  3. figure/04-design/fig5_rift_architecture.pdf           (7.000 x 2.38 in)
  4. figure/04-design/fig6_supervisor_shield.pdf           (3.335 x 2.22 in)
"""

import os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = "/root/RIFT-Writing"

fm.fontManager.addfont(os.path.join(ROOT, "arial.ttf"))
fm.fontManager.addfont(os.path.join(ROOT, "arialbd.ttf"))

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


def save_pdf(fig, rel_path):
    out_path = os.path.join(ROOT, rel_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ===========================================================================
# Figure 1: Three-Row Serving Paradigm Comparison (3.335 x 2.02 in)
# ===========================================================================
def build_fig1():
    W, H = 3.335, 2.02
    fig, ax = make_canvas(W, H)

    # Row (a): NoDG / Mixed + DVFS
    y0, h0 = 1.54, 0.44
    rbox(ax, 0.04, y0, W - 0.08, h0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.03, z=1)
    ax.text(0.155, y0 + 0.22, "Req", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_INK, zorder=4)
    arrow(ax, (0.265, y0 + 0.22), (0.385, y0 + 0.22), color=C_INK, lw=0.8, ms=4.8)

    rbox(ax, 0.395, y0 + 0.04, 1.59, 0.36, fc=F_AMBER, ec=C_AMBER, lw=0.85, r=0.03, z=2)
    ax.text(1.19, y0 + 0.32, "Single Shared Clock $\\mathbf{f_M}$", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_AMBER, zorder=4)
    tiles = [
        (0.45, 0.36, F_RED,  C_RED,  T_RED,  "P chunk"),
        (0.84, 0.33, F_BLUE, C_BLUE, T_BLUE, "D step"),
        (1.20, 0.36, F_RED,  C_RED,  T_RED,  "P chunk"),
        (1.59, 0.34, F_BLUE, C_BLUE, T_BLUE, "D step"),
    ]
    for tx, tw, fc, ec, tc, lbl in tiles:
        rbox(ax, tx, y0 + 0.075, tw, 0.17, fc=fc, ec=ec, lw=0.7, r=0.02, z=3)
        ax.text(tx + tw / 2, y0 + 0.16, lbl, ha="center", va="center", fontsize=5.8, fontweight="bold", color=tc, zorder=4)

    arrow(ax, (1.995, y0 + 0.22), (2.105, y0 + 0.22), color=C_RED, lw=0.9, ms=5.0)
    rbox(ax, 2.115, y0 + 0.04, 1.14, 0.36, fc=F_RED, ec=C_RED, lw=0.8, r=0.03, z=2)
    ax.text(2.685, y0 + 0.295, "Co-Location & Clock Tax", ha="center", va="center", fontsize=6.1, fontweight="bold", color=T_RED, zorder=4)
    ax.text(2.685, y0 + 0.135, "Fused P/D interference\n+ shared clock $f_M$", ha="center", va="center",
            fontsize=5.95, color=C_INK, linespacing=1.18, zorder=4)
    ax.text(W / 2, 1.445, "(a) Co-Located Mixed + DVFS (vLLM, DynamoLLM)", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    # Row (b): Pure PD Disaggregation + DVFS
    y1, h1 = 0.89, 0.44
    rbox(ax, 0.04, y1, W - 0.08, h1, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.03, z=1)
    ax.text(0.155, y1 + 0.22, "Req", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_INK, zorder=4)
    arrow(ax, (0.265, y1 + 0.22), (0.385, y1 + 0.22), color=C_INK, lw=0.8, ms=4.8)

    rbox(ax, 0.395, y1 + 0.055, 0.56, 0.33, fc=F_RED, ec=C_RED, lw=0.85, r=0.03, z=2)
    ax.text(0.675, y1 + 0.275, "P Pool", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_RED, zorder=4)
    ax.text(0.675, y1 + 0.135, "high $f_P$", ha="center", va="center", fontsize=6.1, color=C_INK, zorder=4)

    arrow(ax, (0.965, y1 + 0.22), (1.455, y1 + 0.22), color=C_RED, lw=1.1, ms=5.5)
    ax.text(1.21, y1 + 0.32, "Full-$\\mathbf{L}$ KV", ha="center", va="center", fontsize=6.1, fontweight="bold", color=T_RED, zorder=4)
    ax.text(1.21, y1 + 0.115, "PCIe/RDMA\nhandoff", ha="center", va="center", fontsize=5.7, color=T_RED, linespacing=1.1, zorder=4)

    rbox(ax, 1.465, y1 + 0.055, 0.52, 0.33, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=2)
    ax.text(1.725, y1 + 0.275, "D Pool", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(1.725, y1 + 0.135, "low $f_D$", ha="center", va="center", fontsize=6.1, color=C_INK, zorder=4)

    arrow(ax, (1.995, y1 + 0.22), (2.105, y1 + 0.22), color=C_RED, lw=0.9, ms=5.0)
    rbox(ax, 2.115, y1 + 0.04, 1.14, 0.36, fc=F_RED, ec=C_RED, lw=0.8, r=0.03, z=2)
    ax.text(2.685, y1 + 0.29, "Handoff & Silo Tax", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_RED, zorder=4)
    ax.text(2.685, y1 + 0.135, "APC hits & short reqs\npay KV + pool split", ha="center", va="center",
            fontsize=5.95, color=C_INK, linespacing=1.18, zorder=4)
    ax.text(W / 2, 0.795, "(b) Pure PD Disaggregation + DVFS (DistServe, GreenLLM)", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    # Row (c): RIFT Unified Adaptive SeDG + Slack DVFS + L1 Parking
    y2, h2 = 0.16, 0.54
    rbox(ax, 0.04, y2, W - 0.08, h2, fc="#F4F8FB", ec=C_BLUE, lw=0.85, r=0.03, z=1)

    rbox(ax, 0.09, y2 + 0.06, 0.78, 0.42, fc=F_TEAL, ec=C_TEAL, lw=0.85, r=0.03, z=2)
    ax.text(0.48, y2 + 0.37, "2D/APC", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(0.48, y2 + 0.25, "SeDG Gate", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(0.48, y2 + 0.12, "($\\tau$, $\\gamma_{\\mathrm{apc}}$)", ha="center", va="center", fontsize=5.9, color=C_INK, zorder=4)

    arrow(ax, (0.87, y2 + 0.35), (1.04, y2 + 0.39), color=C_RED, lw=0.85, ms=4.8)
    arrow(ax, (0.87, y2 + 0.19), (1.04, y2 + 0.16), color=C_AMBER, lw=0.85, ms=4.8)

    rbox(ax, 1.05, y2 + 0.295, 0.65, 0.195, fc=F_RED, ec=C_RED, lw=0.8, r=0.025, z=2)
    ax.text(1.375, y2 + 0.392, "P @ Slack $f_P$", ha="center", va="center", fontsize=6.15, fontweight="bold", color=T_RED, zorder=4)

    arrow(ax, (1.70, y2 + 0.392), (1.94, y2 + 0.392), color=C_BLUE, lw=0.85, ms=4.8)
    ax.text(1.82, y2 + 0.455, "KV", ha="center", va="center", fontsize=5.7, fontweight="bold", color=T_BLUE, zorder=4)

    rbox(ax, 1.95, y2 + 0.295, 0.65, 0.195, fc=F_BLUE, ec=C_BLUE, lw=0.8, r=0.025, z=2)
    ax.text(2.275, y2 + 0.392, "D @ Slack $f_D$", ha="center", va="center", fontsize=6.15, fontweight="bold", color=T_BLUE, zorder=4)

    rbox(ax, 1.05, y2 + 0.055, 1.55, 0.205, fc=F_AMBER, ec=C_AMBER, lw=0.8, r=0.025, z=2)
    ax.text(1.825, y2 + 0.157, "M @ Slack $f_M$ (Warm APC / Short)", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=T_AMBER, zorder=4)

    rbox(ax, 2.67, y2 + 0.055, 0.58, 0.435, fc=F_GRAY, ec=C_GRAY, lw=0.85, ls="--", r=0.03, z=2)
    ax.text(2.96, y2 + 0.365, "ParkedL1", ha="center", va="center", fontsize=6.3, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(2.96, y2 + 0.24, "31\u201340 W", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_TEAL, zorder=4)
    ax.text(2.96, y2 + 0.12, "~150 ms", ha="center", va="center", fontsize=5.9, color=T_GRAY, zorder=4)

    ax.text(W / 2, 0.065, "(c) RiftServe: Frequency-Decoupled SeDG, Slack DVFS & L1 Parking", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=T_BLUE, zorder=5)

    save_pdf(fig, "figure/01-introduction/fig1_intro_paradigm.pdf")


# ===========================================================================
# Figure 2: LLM Serving & DVFS Background (3.335 x 1.88 in)
# ===========================================================================
def build_fig2():
    W, H = 3.335, 1.88
    fig, ax = make_canvas(W, H)

    py, ph = 0.22, 1.62
    lx, lw = 0.04, 1.58
    rx, rw = 1.715, 1.58

    # Panel (a): Phase & Clock Asymmetry
    rbox(ax, lx, py, lw, ph, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)
    rbox(ax, lx + 0.07, py + 1.00, lw - 0.14, 0.55, fc=F_RED, ec=C_RED, lw=0.85, r=0.03, z=2)
    ax.text(lx + lw / 2, py + 1.46, "Prefill (Compute-bound)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_RED, zorder=4)
    ax.text(lx + lw / 2, py + 1.325, "Scales w/ $L_u$ · High opt. $f_P$", ha="center", va="center", fontsize=6.0, color=C_INK, zorder=4)

    bar_y1 = py + 1.18
    ax.text(lx + 0.13, bar_y1 + 0.024, "SM", ha="left", va="center", fontsize=5.7, fontweight="bold", color=T_RED, zorder=4)
    ax.add_patch(Rectangle((lx + 0.33, bar_y1), 0.50, 0.048, fc="#FFFFFF", ec=C_RED, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 0.33, bar_y1), 0.45, 0.048, fc=C_RED, ec="none", zorder=4))
    ax.text(lx + 0.88, bar_y1 + 0.024, "Mem", ha="left", va="center", fontsize=5.7, color=T_GRAY, zorder=4)
    ax.add_patch(Rectangle((lx + 1.14, bar_y1), 0.32, 0.048, fc="#FFFFFF", ec=C_GRAY, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 1.14, bar_y1), 0.09, 0.048, fc=C_GRAY, ec="none", zorder=4))
    ax.text(lx + lw / 2, py + 1.07, "High clock $f_P$ cuts TTFT", ha="center", va="center", fontsize=5.85, color=T_RED, zorder=4)

    rbox(ax, lx + 0.10, py + 0.68, lw - 0.20, 0.21, fc=F_AMBER, ec=C_AMBER, lw=0.85, r=0.025, z=3)
    ax.text(lx + lw / 2, py + 0.785, "1 Shared GPU Clock Domain", ha="center", va="center", fontsize=6.3, fontweight="bold", color=T_AMBER, zorder=4)
    arrow(ax, (lx + lw / 2, py + 0.895), (lx + lw / 2, py + 0.995), color=C_AMBER, lw=0.95, style="<|-|>", ms=4.4)
    arrow(ax, (lx + lw / 2, py + 0.58), (lx + lw / 2, py + 0.675), color=C_AMBER, lw=0.95, style="<|-|>", ms=4.4)

    rbox(ax, lx + 0.07, py + 0.055, lw - 0.14, 0.52, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=2)
    ax.text(lx + lw / 2, py + 0.49, "Decode (Memory-BW-bound)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(lx + lw / 2, py + 0.36, "Scales w/ $C = L + K/2$", ha="center", va="center", fontsize=6.0, color=C_INK, zorder=4)
    bar_y2 = py + 0.22
    ax.text(lx + 0.13, bar_y2 + 0.024, "SM", ha="left", va="center", fontsize=5.7, color=T_GRAY, zorder=4)
    ax.add_patch(Rectangle((lx + 0.33, bar_y2), 0.32, 0.048, fc="#FFFFFF", ec=C_GRAY, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 0.33, bar_y2), 0.08, 0.048, fc=C_GRAY, ec="none", zorder=4))
    ax.text(lx + 0.70, bar_y2 + 0.024, "Mem", ha="left", va="center", fontsize=5.7, fontweight="bold", color=T_BLUE, zorder=4)
    ax.add_patch(Rectangle((lx + 0.96, bar_y2), 0.50, 0.048, fc="#FFFFFF", ec=C_BLUE, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 0.96, bar_y2), 0.45, 0.048, fc=C_BLUE, ec="none", zorder=4))
    ax.text(lx + lw / 2, py + 0.115, "Low opt. $f_D$ saves power", ha="center", va="center", fontsize=5.85, color=T_BLUE, zorder=4)

    ax.text(lx + lw / 2, 0.09, "(a) Phase & Clock Asymmetry", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    # Panel (b): APC vs P->D KV Handoff
    rbox(ax, rx, py, rw, ph, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)
    ax.text(rx + rw / 2, py + 1.515, "Warm-Prefix Prompt (Length $\\mathbf{L}$)", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=C_INK, zorder=4)

    bar_x, bar_y, bar_w, bar_h = rx + 0.08, py + 1.25, rw - 0.16, 0.185
    hit_w = bar_w * 0.72
    miss_w = bar_w - hit_w
    rbox(ax, bar_x, bar_y, hit_w - 0.015, bar_h, fc=F_TEAL, ec=C_TEAL, lw=0.8, r=0.02, z=2)
    ax.text(bar_x + (hit_w - 0.015) / 2, bar_y + bar_h / 2, "APC Prefix ($L - L_u$)",
            ha="center", va="center", fontsize=5.85, fontweight="bold", color=T_TEAL, zorder=4)
    rbox(ax, bar_x + hit_w, bar_y, miss_w, bar_h, fc=F_RED, ec=C_RED, lw=0.8, r=0.02, z=2)
    ax.text(bar_x + hit_w + miss_w / 2, bar_y + bar_h / 2, "$L_u$", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=T_RED, zorder=4)

    arrow(ax, (rx + rw / 2, bar_y - 0.01), (rx + rw / 2, py + 1.125), color=C_INK, lw=0.85, ms=4.8)
    rbox(ax, rx + 0.08, py + 0.80, rw - 0.16, 0.315, fc=F_RED, ec=C_RED, lw=0.85, r=0.03, z=2)
    ax.text(rx + rw / 2, py + 1.02, "Prefill Engine (APC Hit)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_RED, zorder=4)
    ax.text(rx + rw / 2, py + 0.89, "Skips prefix compute ($L_u <\\!\\!< L$)", ha="center", va="center", fontsize=6.0, color=C_INK, zorder=4)

    arrow(ax, (rx + 0.24, py + 0.795), (rx + 0.24, py + 0.385), color=C_RED, lw=1.35, ms=6.0)
    rbox(ax, rx + 0.35, py + 0.44, 1.15, 0.305, fc="#FFF5F5", ec=C_RED, lw=0.8, ls="--", r=0.025, z=3)
    ax.text(rx + 0.925, py + 0.65, "PUT_ASYNC (PCIe/RDMA)", ha="center", va="center", fontsize=5.85, fontweight="bold", color=T_RED, zorder=4)
    ax.text(rx + 0.925, py + 0.52, "Transfers full-$\\mathbf{L}$ KV!", ha="center", va="center", fontsize=6.1, fontweight="bold", color=T_RED, zorder=4)

    rbox(ax, rx + 0.08, py + 0.06, rw - 0.16, 0.315, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=2)
    ax.text(rx + rw / 2, py + 0.275, "Decode Engine (Stateless PD)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(rx + rw / 2, py + 0.145, "Receives all $L$ KV blocks", ha="center", va="center", fontsize=6.0, color=C_INK, zorder=4)

    ax.text(rx + rw / 2, 0.09, "(b) APC vs. P\u2192D KV Handoff", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    save_pdf(fig, "figure/02-background/fig2_llm_dvfs_background.pdf")


# ===========================================================================
# Figure 5: End-to-End RIFT Architecture (Double-Column: 7.000 x 2.22 in)
# ===========================================================================
def build_fig5():
    W, H = 7.000, 2.22
    dy = -0.16
    fig, ax = make_canvas(W, H)

    # Top Data Path: RIFT Proxy -> vLLM V1 Runtime
    ax.plot([1.24, 1.35, 1.35, 6.26], [1.45 + dy, 1.45 + dy, 2.28 + dy, 2.28 + dy], color=C_BLUE, lw=0.95, ls="--", zorder=4)
    arrow(ax, (6.26, 2.28 + dy), (6.26, 2.15 + dy), color=C_BLUE, lw=0.95, ms=5.0, ls="--")
    rbox(ax, 2.12, 2.21 + dy, 2.95, 0.14, fc="#FFFFFF", ec=C_BLUE, lw=0.65, r=0.025, z=5)
    ax.text(3.595, 2.28 + dy, "Data Path: /v1/completions · M / P_ONLY / PD Streaming",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color=T_BLUE, zorder=6)

    # Col 1: Clients + RIFT Proxy
    rbox(ax, 0.06, 1.67 + dy, 1.18, 0.36, fc=F_GRAY, ec=C_GRAY, lw=0.8, r=0.03, z=2)
    ax.text(0.65, 1.915 + dy, "Clients", ha="center", va="center", fontsize=7.1, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(0.65, 1.76 + dy, "/v1/completions", ha="center", va="center", fontsize=6.2, color=C_INK, zorder=4)
    arrow(ax, (0.65, 1.665 + dy), (0.65, 1.525 + dy), color=C_INK, lw=0.85, ms=4.8)

    rbox(ax, 0.06, 0.22 + dy, 1.18, 1.30, fc="#EBF5FB", ec=C_BLUE, lw=0.9, r=0.035, z=2)
    rbox(ax, 0.06, 1.21 + dy, 1.18, 0.31, fc=C_BLUE, ec=C_BLUE, lw=0.9, r=0.03, z=3)
    ax.text(0.65, 1.42 + dy, "RiftServe Proxy", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(0.65, 1.285 + dy, "PdStreamSession", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#D4E6F1", zorder=4)

    for py_i, txt in [(0.925, "16-tok Prefix\nHashing"), (0.595, "M / P_ONLY / PD\nSSE Overlap"), (0.275, "TTFT / TPOT\nTelemetry")]:
        rbox(ax, 0.12, py_i + dy, 1.06, 0.25, fc="#FFFFFF", ec=C_BLUE, lw=0.6, r=0.02, z=3)
        ax.text(0.65, py_i + dy + 0.125, txt, ha="center", va="center", fontsize=6.1, color=C_INK, linespacing=1.12, zorder=4)

    # Seam S1
    arrow(ax, (1.25, 1.30 + dy), (1.45, 1.30 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    arrow(ax, (1.25, 0.99 + dy), (1.45, 0.99 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, 1.265, 1.07 + dy, 0.17, 0.15, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(1.35, 1.145 + dy, "S1", ha="center", va="center", fontsize=6.1, fontweight="bold", color=T_TEAL, zorder=7)

    # Col 2: Control Plane + Single-Source C++17 Core
    cx, cw = 1.46, 2.96
    rbox(ax, cx, 0.92 + dy, cw, 1.22, fc="#F4FBF9", ec=C_TEAL, lw=0.95, r=0.035, z=2)
    rbox(ax, cx, 1.93 + dy, cw, 0.21, fc=C_TEAL, ec=C_TEAL, lw=0.9, r=0.03, z=3)
    ax.text(cx + cw / 2, 2.035 + dy, "Control Plane (RiftPolicy)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#FFFFFF", zorder=4)

    mw, mh = 1.38, 0.435
    rbox(ax, cx + 0.07, 1.445 + dy, mw, mh, fc="#FFFFFF", ec=C_TEAL, lw=0.75, r=0.025, z=3)
    ax.text(cx + 0.07 + mw / 2, 1.80 + dy, "Slow Loop (6\u201310 s)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(cx + 0.07 + mw / 2, 1.60 + dy, "PoolPlanner (Exact DP)\n+ C++ PlanSupervisor (3 Gates)", ha="center", va="center",
            fontsize=6.0, color=C_INK, linespacing=1.20, zorder=4)

    rbox(ax, cx + 1.51, 1.445 + dy, mw, mh, fc="#FFFFFF", ec=C_AMBER, lw=0.75, r=0.025, z=3)
    ax.text(cx + 1.51 + mw / 2, 1.80 + dy, "Fast Loop (1 Hz)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_AMBER, zorder=4)
    ax.text(cx + 1.51 + mw / 2, 1.60 + dy, "BudgetAwareShield (4-Latch)\nPer-Instance Slack DVFS", ha="center", va="center",
            fontsize=6.0, color=C_INK, linespacing=1.20, zorder=4)

    rbox(ax, cx + 0.07, 0.965 + dy, mw, mh, fc="#FFFFFF", ec=C_BLUE, lw=0.75, r=0.025, z=3)
    ax.text(cx + 0.07 + mw / 2, 1.32 + dy, "Microsecond Routing", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(cx + 0.07 + mw / 2, 1.12 + dy, "OnlineScheduler · 2D/APC Gate\nPrefixBlockCache · Anti-Herding", ha="center", va="center",
            fontsize=5.9, color=C_INK, linespacing=1.20, zorder=4)

    rbox(ax, cx + 1.51, 0.965 + dy, mw, mh, fc="#FFFFFF", ec=C_GRAY, lw=0.75, r=0.025, z=3)
    ax.text(cx + 1.51 + mw / 2, 1.32 + dy, "Online Adaptation", ha="center", va="center", fontsize=6.5, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(cx + 1.51 + mw / 2, 1.12 + dy, "4-Mult Residual Calibrator\nStratified KM Survival Est.", ha="center", va="center",
            fontsize=6.0, color=C_INK, linespacing=1.20, zorder=4)

    # Seam S2
    for ax_x in [cx + 0.55, cx + 2.41]:
        arrow(ax, (ax_x, 0.915 + dy), (ax_x, 0.76 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, cx + 0.80, 0.77 + dy, 1.36, 0.135, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(cx + 1.48, 0.838 + dy, "S2: pybind11 Single-Source ABI", ha="center", va="center", fontsize=6.0, fontweight="bold", color=T_TEAL, zorder=7)

    # C++17 Core (6 modules including PlanSupervisor!)
    rbox(ax, cx, 0.22 + dy, cw, 0.535, fc=F_TEAL, ec=C_TEAL, lw=0.95, r=0.035, z=2)
    ax.text(cx + cw / 2, 0.665 + dy, "Single-Source C++17 Core (rift._core)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=T_TEAL, zorder=4)

    core_specs = [
        ("PerfEnergy\nModel",  0.46),
        ("Pool\nPlanner",      0.40),
        ("Plan\nSupervisor",   0.48),
        ("Online\nScheduler",  0.46),
        ("BudgetAware\nShield", 0.52),
        ("Nvml\nEngine",       0.38),
    ]
    gap = 0.032
    total_w = sum(w for _, w in core_specs) + gap * (len(core_specs) - 1)
    bx = cx + (cw - total_w) / 2
    for label, pw in core_specs:
        rbox(ax, bx, 0.265 + dy, pw, 0.305, fc="#FFFFFF", ec=C_TEAL, lw=0.7, r=0.02, z=3)
        ax.text(bx + pw / 2, 0.418 + dy, label, ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_INK, linespacing=1.15, zorder=4)
        bx += pw + gap

    # Seam S3
    arrow(ax, (4.43, 1.52 + dy), (4.61, 1.52 + dy), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    arrow(ax, (4.43, 0.51 + dy), (4.61, 0.51 + dy), color=C_GRAY, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, 4.435, 0.95 + dy, 0.17, 0.15, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(4.52, 1.025 + dy, "S3", ha="center", va="center", fontsize=6.1, fontweight="bold", color=T_TEAL, zorder=7)

    # Col 3: Actuator Seam
    ax_c, aw_c = 4.62, 0.83
    rbox(ax, ax_c, 0.22 + dy, aw_c, 1.92, fc=F_PANEL, ec=C_GRAY, lw=0.85, r=0.035, z=2)
    rbox(ax, ax_c, 1.93 + dy, aw_c, 0.21, fc=C_GRAY, ec=C_GRAY, lw=0.85, r=0.03, z=3)
    ax.text(ax_c + aw_c / 2, 2.035 + dy, "Actuator Seam", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF", zorder=4)

    rbox(ax, ax_c + 0.055, 1.02 + dy, aw_c - 0.11, 0.84, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.025, z=3)
    ax.text(ax_c + aw_c / 2, 1.72 + dy, "LiveVllm\nAdapter", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_BLUE, linespacing=1.12, zorder=4)
    ax.text(ax_c + aw_c / 2, 1.30 + dy, "NVML [210,f]\nL1 Park/Wake\nBoot NCCL\nSoft Drain", ha="center", va="center",
            fontsize=5.95, color=C_INK, linespacing=1.24, zorder=4)

    rbox(ax, ax_c + 0.055, 0.28 + dy, aw_c - 0.11, 0.66, fc=F_GRAY, ec=C_GRAY, lw=0.8, ls="--", r=0.025, z=3)
    ax.text(ax_c + aw_c / 2, 0.75 + dy, "DesQueue\nAdapter", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_GRAY, linespacing=1.12, zorder=4)
    ax.text(ax_c + aw_c / 2, 0.45 + dy, "Parity DES\nDigital Twin\n(1:1 Core)", ha="center", va="center",
            fontsize=5.95, color=T_GRAY, linespacing=1.22, zorder=4)

    arrow(ax, (5.46, 1.79 + dy), (5.58, 1.79 + dy), color=C_BLUE, lw=0.9, ms=4.8)
    arrow(ax, (5.46, 1.19 + dy), (5.58, 1.19 + dy), color=C_BLUE, lw=0.9, ms=4.8)

    # Col 4: vLLM V1 + 4 Physical GPU States
    gx, gw = 5.59, 1.35
    rbox(ax, gx, 0.22 + dy, gw, 1.92, fc=F_PANEL, ec=C_BLUE, lw=0.9, r=0.035, z=2)
    rbox(ax, gx + 0.05, 1.65 + dy, gw - 0.10, 0.44, fc="#EBF5FB", ec=C_BLUE, lw=0.8, r=0.025, z=3)
    ax.text(gx + gw / 2, 1.99 + dy, "vLLM V1 Runtime", ha="center", va="center", fontsize=6.8, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(gx + gw / 2, 1.79 + dy, "RiftV1Scheduler / Worker\nAsync P2pNccl + APC Skip", ha="center", va="center",
            fontsize=5.8, color=C_INK, linespacing=1.2, zorder=4)

    cards = [
        (1.32, 0.27, F_RED,   C_RED,   T_RED,   "-",  "P Pool · Slack $f_P$",    ""),
        (0.93, 0.27, F_BLUE,  C_BLUE,  T_BLUE,  "-",  "D Pool · Slack $f_D$",    ""),
        (0.59, 0.27, F_AMBER, C_AMBER, T_AMBER, "-",  "M Pool · Slack $f_M$",    "Chunk $c_M$ = 2,048"),
        (0.26, 0.27, F_GRAY,  C_GRAY,  T_GRAY,  "--", "ParkedL1 (31\u201340 W)", "VRAM-resident (~150 ms)"),
    ]
    for cy, ch, fc, ec, tc, ls, l1, l2 in cards:
        rbox(ax, gx + 0.06, cy + dy, gw - 0.12, ch, fc=fc, ec=ec, lw=0.8, ls=ls, r=0.025, z=3)
        if l2:
            ax.text(gx + gw / 2, cy + dy + ch * 0.67, l1, ha="center", va="center", fontsize=6.1, fontweight="bold", color=tc, zorder=4)
            ax.text(gx + gw / 2, cy + dy + ch * 0.27, l2, ha="center", va="center", fontsize=5.65, color=C_INK, zorder=4)
        else:
            ax.text(gx + gw / 2, cy + dy + ch / 2, l1, ha="center", va="center", fontsize=6.1, fontweight="bold", color=tc, zorder=4)

    arrow(ax, (gx + gw / 2 - 0.20, 1.315 + dy), (gx + gw / 2 - 0.20, 1.205 + dy), color=C_RED, lw=0.95, ms=4.5)
    ax.text(gx + gw / 2 - 0.13, 1.26 + dy, "Async P2P KV", ha="left", va="center", fontsize=5.75, fontweight="bold", color=T_RED, zorder=5)

    save_pdf(fig, "figure/04-design/fig5_rift_architecture.pdf")


# ===========================================================================
# Figure 6: PlanSupervisor State Machine & 1 Hz Shield Cascade (3.335 x 2.28 in)
# ===========================================================================
def build_fig6():
    W, H = 3.335, 2.28
    fig, ax = make_canvas(W, H)

    # Panel (a): C++ PlanSupervisor 3-Gate Paradigm Guard (top half, zero label overlap!)
    ay0, ah0 = 1.28, 0.96
    rbox(ax, 0.04, ay0, W - 0.08, ah0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    rbox(ax, 0.10, ay0 + 0.21, 0.88, 0.32, fc=F_AMBER, ec=C_AMBER, lw=0.85, r=0.03, z=3)
    ax.text(0.54, ay0 + 0.425, "Pure-Mixed", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_AMBER, zorder=4)
    ax.text(0.54, ay0 + 0.285, "$n_M = S - n_{L1}$", ha="center", va="center", fontsize=5.8, color=C_INK, zorder=4)

    rbox(ax, 1.18, ay0 + 0.61, 0.98, 0.30, fc=F_TEAL, ec=C_TEAL, lw=0.85, r=0.03, z=3)
    ax.text(1.67, ay0 + 0.815, "3-Pool Hybrid", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(1.67, ay0 + 0.685, "P + D + M (SeDG)", ha="center", va="center", fontsize=5.8, color=C_INK, zorder=4)

    rbox(ax, 2.34, ay0 + 0.21, 0.88, 0.32, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=3)
    ax.text(2.78, ay0 + 0.425, "Pure-PD", ha="center", va="center", fontsize=6.4, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(2.78, ay0 + 0.285, "$n_P + n_D = S - n_{L1}$", ha="center", va="center", fontsize=5.7, color=C_INK, zorder=4)

    # Pure-Mixed <-> 3-Pool Hybrid (Gate 3 outer teal + Gate 2 escape inner red)
    arrow(ax, (0.48, ay0 + 0.535), (1.17, ay0 + 0.79), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.5, rad=-0.16)
    arrow(ax, (1.17, ay0 + 0.67), (0.80, ay0 + 0.535), color=C_RED, lw=0.85, style="-|>", ms=4.4, rad=-0.06)
    ax.text(0.54, ay0 + 0.85, "Gate 3: 3% hyst.\n15 s cd · 2/3-strk", ha="center", va="center",
            fontsize=5.85, fontweight="bold", color=T_TEAL, linespacing=1.10, zorder=5)
    ax.text(1.03, ay0 + 0.655, "G2", ha="center", va="center",
            fontsize=5.85, fontweight="bold", color=T_RED,
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.92), zorder=6)

    # Pure-PD <-> 3-Pool Hybrid (Gate 3 symmetric teal + Gate 1 fabric red)
    arrow(ax, (2.84, ay0 + 0.535), (2.17, ay0 + 0.79), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.5, rad=0.16)
    arrow(ax, (2.52, ay0 + 0.535), (2.17, ay0 + 0.67), color=C_RED, lw=0.85, style="-|>", ms=4.4, rad=0.06)
    ax.text(2.77, ay0 + 0.885, "Gate 1 ($\\rho_{\\mathrm{fab}}\\geq 0.88$)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_RED, zorder=5)
    ax.text(2.77, ay0 + 0.775, "Gate 3 (PD $\\leftrightarrow$ H)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_TEAL, zorder=5)

    arrow(ax, (2.33, ay0 + 0.41), (0.99, ay0 + 0.41), color=C_RED, lw=1.0, ms=4.8)
    ax.text(1.66, ay0 + 0.485, "Gate 2 Escape: KV / batch / ITL", ha="center", va="center",
            fontsize=5.85, fontweight="bold", color=T_RED, zorder=5)

    arrow(ax, (0.99, ay0 + 0.27), (2.33, ay0 + 0.27), color=C_GRAY, lw=0.9, ls="--", ms=4.6)
    ax.text(W / 2, ay0 + 0.095, "Non-trapping veto (\u226555/70% $B_{\\max}$ or \u226570/72% KV; 25\u201335 s)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_GRAY, zorder=5)

    ax.text(W / 2, 1.17, "(a) C++ PlanSupervisor 3-Gate Paradigm State Machine",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    # Panel (b): Dual-Timescale Margin Separation & 1 Hz BudgetAwareShield Cascade
    by0, bh0 = 0.17, 0.89
    rbox(ax, 0.04, by0, W - 0.08, bh0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    px0, px1 = 0.62, 3.22
    py0, py1 = by0 + 0.11, by0 + 0.76

    def map_y(val):
        return py0 + (val - 0.62) / (1.04 - 0.62) * (py1 - py0)

    s0, s1, s2, s3, s4 = px0, 1.24, 1.88, 2.52, px1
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

    ax.text(px0 - 0.04, y_slo,   "SLO 1.0",                 ha="right", va="center", fontsize=6.0, fontweight="bold", color=C_INK,  zorder=4)
    ax.text(px0 - 0.04, y_theta, "$\\mathbf{\\theta}$=0.90", ha="right", va="center", fontsize=6.0, fontweight="bold", color=T_RED,  zorder=4)
    ax.text(px0 - 0.04, y_sigma, "$\\mathbf{\\sigma}$=0.80", ha="right", va="center", fontsize=6.0, fontweight="bold", color=T_TEAL, zorder=4)

    cx_pts = np.array([0.64, 0.92, 1.12, 1.24, 1.56, 1.88, 2.20, 2.52, 2.78, 3.00, 3.18])
    cy_val = np.array([0.79, 0.80, 0.85, 0.91, 0.95, 0.965, 0.94, 0.89, 0.84, 0.805, 0.795])
    ax.plot(cx_pts, map_y(cy_val), color=C_BLUE, lw=1.5, zorder=5)
    ax.scatter([1.24], [map_y(0.91)], s=13, color=C_RED, zorder=6)

    ax.text(px0 + 0.03, py1 + 0.042,
            "1 Hz Shield Cascade (Deadband $\\mathbf{\\theta} - \\mathbf{\\sigma} = \\mathbf{0.10}$)",
            ha="left", va="center", fontsize=6.2, fontweight="bold", color=T_BLUE, zorder=5)

    ax.text(0.96, map_y(0.955), "Burst", ha="center", va="center", fontsize=5.9, fontweight="bold", color=T_RED, zorder=5)
    arrow(ax, (1.08, map_y(0.945)), (1.20, map_y(0.916)), color=C_RED, lw=0.75, ms=4.0)

    lbl_y = map_y(0.692)
    stages = [
        ((s0 + s1) / 2, T_TEAL,  "Planner\n6\u201310 s DP"),
        ((s1 + s2) / 2, T_AMBER, "Lv1\n+2 Tiers"),
        ((s2 + s3) / 2, T_RED,   "1-Tick Lv2\nL1 Wake"),
        ((s3 + s4) / 2, T_BLUE,  "4-Latch\nDecay"),
    ]
    for sx_c, tc, txt in stages:
        ax.text(sx_c, lbl_y, txt, ha="center", va="center", fontsize=5.9, fontweight="bold", color=tc, linespacing=1.15, zorder=4)

    ax.text(px1, by0 + 0.045, "Time $t$ \u2192", ha="right", va="center", fontsize=5.9, color=T_GRAY, zorder=4)
    ax.text(W / 2, 0.055, "(b) Margin Separation & 1 Hz BudgetAwareShield",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=5)

    save_pdf(fig, "figure/04-design/fig6_supervisor_shield.pdf")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig5()
    build_fig6()
    print("All 4 vector schematic PDFs generated successfully.")
