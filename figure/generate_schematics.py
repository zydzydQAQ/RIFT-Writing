#!/usr/bin/env python3
"""
Generate publication-grade vector PDF schematic & architecture diagrams for RIFT (OSDI'27).

Owned figures:
  1. figure/01-introduction/fig1_intro_paradigm.pdf        (3.333 x 1.95 in)
  2. figure/02-background/fig2_llm_dvfs_background.pdf     (3.333 x 1.85 in)
  3. figure/04-design/fig5_rift_architecture.pdf           (7.000 x 2.35 in)
  4. figure/04-design/fig6_temporal_chunk_window.pdf       (3.333 x 2.05 in)
"""

import os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = "/root/RIFT-Writing"

# ---------------------------------------------------------------------------
# Typography & Font Setup (Strict OSDI'27 Spec)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Unified Colorblind / Grayscale-Safe Palette
# ---------------------------------------------------------------------------
C_BLUE   = "#1B4F72"   # Hero / RIFT / Decode pool
F_BLUE   = "#D4E6F1"
T_BLUE   = "#154360"

C_RED    = "#C0392B"   # Prefill pool / Alert
F_RED    = "#FADBD8"
T_RED    = "#922B21"

C_AMBER  = "#D68910"   # Mixed pool / Temporal
F_AMBER  = "#FCF3CF"
T_AMBER  = "#7E5109"

C_TEAL   = "#16A085"   # Control / C++ Core
F_TEAL   = "#D1F2EB"
T_TEAL   = "#0E6655"

C_GRAY   = "#5D6D7E"   # Parked L1 / Neutral
F_GRAY   = "#EAEDED"
T_GRAY   = "#2C3E50"

C_BORDER = "#B2BABB"
F_PANEL  = "#FAFBFB"
C_INK    = "#1C2833"


def make_canvas(width, height):
    """Create a 1:1 physical-inch canvas with zero margins and hidden axes."""
    fig = plt.figure(figsize=(width, height), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=0.75, ls="-", r=0.035, z=2):
    """Draw a crisp rounded rectangle with exact outer bounding box (x, y, w, h)."""
    pad = min(r, w * 0.25, h * 0.25)
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        max(w - 2 * pad, 1e-4),
        max(h - 2 * pad, 1e-4),
        boxstyle=f"round,pad={pad},rounding_size={pad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, p0, p1, color=C_INK, lw=0.85, style="-|>", ms=5.5, ls="-", rad=0.0, z=5):
    """Draw a clean vector arrow between two points in inch coordinates."""
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=style,
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=z,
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
# Figure 1: Three-Row Paradigm Comparison (Single-Column: 3.333 x 1.95 in)
# ===========================================================================
def build_fig1():
    W, H = 3.333, 1.95
    fig, ax = make_canvas(W, H)

    # -----------------------------------------------------------------------
    # Row (a): NoDG / Mixed + DVFS
    # -----------------------------------------------------------------------
    y0, h0 = 1.49, 0.43
    rbox(ax, 0.04, y0, W - 0.08, h0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.03, z=1)

    ax.text(0.155, y0 + 0.215, "Req", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C_INK, zorder=4)
    arrow(ax, (0.265, y0 + 0.215), (0.39, y0 + 0.215), color=C_INK, lw=0.8, ms=4.8)

    # Shared Mixed GPU container (wider so P chunk tiles breathe cleanly)
    rbox(ax, 0.40, y0 + 0.04, 1.60, 0.35, fc=F_AMBER, ec=C_AMBER, lw=0.85, r=0.03, z=2)
    ax.text(1.20, y0 + 0.315, "Single Shared GPU Clock $\\mathbf{f_M}$",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color=T_AMBER, zorder=4)

    tiles = [
        (0.455, 0.37, F_RED,  C_RED,  T_RED,  "P chunk"),
        (0.850, 0.33, F_BLUE, C_BLUE, T_BLUE, "D step"),
        (1.205, 0.37, F_RED,  C_RED,  T_RED,  "P chunk"),
        (1.600, 0.34, F_BLUE, C_BLUE, T_BLUE, "D step"),
    ]
    for tx, tw, fc, ec, tc, lbl in tiles:
        rbox(ax, tx, y0 + 0.075, tw, 0.165, fc=fc, ec=ec, lw=0.7, r=0.02, z=3)
        ax.text(tx + tw / 2, y0 + 0.157, lbl, ha="center", va="center",
                fontsize=5.75, fontweight="bold", color=tc, zorder=4)

    arrow(ax, (2.005, y0 + 0.215), (2.115, y0 + 0.215), color=C_RED, lw=0.9, ms=5.0)
    rbox(ax, 2.125, y0 + 0.04, 1.125, 0.35, fc=F_RED, ec=C_RED, lw=0.8, r=0.03, z=2)
    ax.text(2.688, y0 + 0.285, "Clock-Coupling Tax", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_RED, zorder=4)
    ax.text(2.688, y0 + 0.135, "D over-clocked at $f_M$\nor P stalls TPOT",
            ha="center", va="center", fontsize=5.9, color=C_INK, linespacing=1.18, zorder=4)

    # Bottom sub-caption (a)
    ax.text(W / 2, 1.40, "(a) NoDG / Mixed + DVFS (vLLM, DynamoLLM)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)

    # -----------------------------------------------------------------------
    # Row (b): Pure FuDG + DVFS
    # -----------------------------------------------------------------------
    y1, h1 = 0.87, 0.43
    rbox(ax, 0.04, y1, W - 0.08, h1, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.03, z=1)

    ax.text(0.155, y1 + 0.215, "Req", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C_INK, zorder=4)
    arrow(ax, (0.265, y1 + 0.215), (0.39, y1 + 0.215), color=C_INK, lw=0.8, ms=4.8)

    # P Pool
    rbox(ax, 0.40, y1 + 0.055, 0.56, 0.32, fc=F_RED, ec=C_RED, lw=0.85, r=0.03, z=2)
    ax.text(0.68, y1 + 0.265, "P Pool", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=T_RED, zorder=4)
    ax.text(0.68, y1 + 0.135, "high $f_P$", ha="center", va="center",
            fontsize=6.0, color=C_INK, zorder=4)

    # Full-L KV handoff arrow + Tok 1->2 bubble
    arrow(ax, (0.97, y1 + 0.215), (1.46, y1 + 0.215), color=C_RED, lw=1.1, ms=5.5)
    ax.text(1.215, y1 + 0.315, "Full-$\\mathbf{L}$ KV", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=T_RED, zorder=4)
    ax.text(1.215, y1 + 0.115, "Tok 1→2\nbubble", ha="center", va="center",
            fontsize=5.6, color=T_RED, linespacing=1.08, zorder=4)

    # D Pool
    rbox(ax, 1.47, y1 + 0.055, 0.53, 0.32, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=2)
    ax.text(1.735, y1 + 0.265, "D Pool", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(1.735, y1 + 0.135, "low $f_D$", ha="center", va="center",
            fontsize=6.0, color=C_INK, zorder=4)

    # Overhead callout
    arrow(ax, (2.005, y1 + 0.215), (2.115, y1 + 0.215), color=C_RED, lw=0.9, ms=5.0)
    rbox(ax, 2.125, y1 + 0.04, 1.125, 0.35, fc=F_RED, ec=C_RED, lw=0.8, r=0.03, z=2)
    ax.text(2.688, y1 + 0.285, "Handoff Tax", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_RED, zorder=4)
    ax.text(2.688, y1 + 0.135, "APC hits & $K < K_{min}$\nstill copy full-$L$ KV",
            ha="center", va="center", fontsize=5.9, color=C_INK, linespacing=1.18, zorder=4)

    # Bottom sub-caption (b)
    ax.text(W / 2, 0.78, "(b) Pure FuDG + DVFS (DistServe, GreenLLM)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)

    # -----------------------------------------------------------------------
    # Row (c): RIFT (Spatial-Temporal-Frequency)
    # -----------------------------------------------------------------------
    y2, h2 = 0.15, 0.54
    rbox(ax, 0.04, y2, W - 0.08, h2, fc="#F4F8FB", ec=C_BLUE, lw=0.85, r=0.03, z=1)

    # 2D (L_u, K_hat) & APC Gate
    rbox(ax, 0.09, y2 + 0.06, 0.76, 0.42, fc=F_TEAL, ec=C_TEAL, lw=0.85, r=0.03, z=2)
    ax.text(0.47, y2 + 0.365, "2D + APC", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(0.47, y2 + 0.245, "Gate", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(0.47, y2 + 0.125, "($L_u$, $\\hat{K}$), APC", ha="center", va="center",
            fontsize=5.9, color=C_INK, zorder=4)

    # Routing arrows from Gate to Upper (P->D) and Lower (M)
    arrow(ax, (0.85, y2 + 0.35), (1.03, y2 + 0.39), color=C_RED, lw=0.85, ms=4.8)
    arrow(ax, (0.85, y2 + 0.19), (1.03, y2 + 0.16), color=C_AMBER, lw=0.85, ms=4.8)

    # Upper lane: P @ high f_P -> D @ low f_D
    rbox(ax, 1.04, y2 + 0.295, 0.66, 0.195, fc=F_RED, ec=C_RED, lw=0.8, r=0.025, z=2)
    ax.text(1.37, y2 + 0.392, "P @ high $\\mathbf{f_P}$", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=T_RED, zorder=4)

    arrow(ax, (1.70, y2 + 0.392), (1.94, y2 + 0.392), color=C_BLUE, lw=0.85, ms=4.8)
    ax.text(1.82, y2 + 0.455, "KV", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=T_BLUE, zorder=4)

    rbox(ax, 1.95, y2 + 0.295, 0.66, 0.195, fc=F_BLUE, ec=C_BLUE, lw=0.8, r=0.025, z=2)
    ax.text(2.28, y2 + 0.392, "D @ low $\\mathbf{f_D}$", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=T_BLUE, zorder=4)

    # Lower lane: M @ c_M x f_M + Temporal Window
    rbox(ax, 1.04, y2 + 0.055, 1.57, 0.205, fc=F_AMBER, ec=C_AMBER, lw=0.8, r=0.025, z=2)
    ax.text(1.825, y2 + 0.157, "M @ $\\mathbf{c_M} \\times \\mathbf{f_M}$ + Temporal Window",
            ha="center", va="center", fontsize=6.05, fontweight="bold", color=T_AMBER, zorder=4)

    # Far right: ParkedL1 (~37 W) dashed
    rbox(ax, 2.68, y2 + 0.055, 0.56, 0.435, fc=F_GRAY, ec=C_GRAY, lw=0.85, ls="--", r=0.03, z=2)
    ax.text(2.96, y2 + 0.355, "ParkedL1", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(2.96, y2 + 0.235, "~37 W", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C_TEAL, zorder=4)
    ax.text(2.96, y2 + 0.125, "CuMem", ha="center", va="center",
            fontsize=5.7, color=T_GRAY, zorder=4)

    # Bottom sub-caption (c)
    ax.text(W / 2, 0.06, "(c) RIFT (Spatial-Temporal-Frequency)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=T_BLUE, zorder=5)

    save_pdf(fig, "figure/01-introduction/fig1_intro_paradigm.pdf")


# ===========================================================================
# Figure 2: LLM Serving & DVFS Background (Single-Column: 3.333 x 1.85 in)
# ===========================================================================
def build_fig2():
    W, H = 3.333, 1.85
    fig, ax = make_canvas(W, H)

    py, ph = 0.21, 1.60
    lx, lw = 0.04, 1.58
    rx, rw = 1.71, 1.58

    # -----------------------------------------------------------------------
    # Panel (a): Phase & Clock Asymmetry
    # -----------------------------------------------------------------------
    rbox(ax, lx, py, lw, ph, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    # Top card: Prefill
    rbox(ax, lx + 0.07, py + 0.99, lw - 0.14, 0.54, fc=F_RED, ec=C_RED, lw=0.85, r=0.03, z=2)
    ax.text(lx + lw / 2, py + 1.445, "Prefill (Compute-bound)", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=T_RED, zorder=4)
    ax.text(lx + lw / 2, py + 1.315, "Scales w/ $L_u$ · High opt. $f_P$", ha="center", va="center",
            fontsize=5.95, color=C_INK, zorder=4)

    # Mini SM vs HBM utilization bars inside Prefill (cleanly spaced above bottom text)
    bar_y1 = py + 1.175
    ax.text(lx + 0.13, bar_y1 + 0.022, "SM", ha="left", va="center", fontsize=5.6, fontweight="bold", color=T_RED, zorder=4)
    ax.add_patch(Rectangle((lx + 0.33, bar_y1), 0.50, 0.046, fc="#FFFFFF", ec=C_RED, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 0.33, bar_y1), 0.45, 0.046, fc=C_RED, ec="none", zorder=4))
    ax.text(lx + 0.88, bar_y1 + 0.022, "HBM", ha="left", va="center", fontsize=5.6, color=T_GRAY, zorder=4)
    ax.add_patch(Rectangle((lx + 1.14, bar_y1), 0.32, 0.046, fc="#FFFFFF", ec=C_GRAY, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 1.14, bar_y1), 0.09, 0.046, fc=C_GRAY, ec="none", zorder=4))
    ax.text(lx + lw / 2, py + 1.065, "High clock $f_P$ cuts TTFT", ha="center", va="center",
            fontsize=5.75, color=T_RED, zorder=4)

    # Middle coupling bar: Shared GPU Clock Domain
    rbox(ax, lx + 0.10, py + 0.675, lw - 0.20, 0.205, fc=F_AMBER, ec=C_AMBER, lw=0.85, r=0.025, z=3)
    ax.text(lx + lw / 2, py + 0.778, "1 Shared GPU Clock Domain", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=T_AMBER, zorder=4)
    arrow(ax, (lx + lw / 2, py + 0.885), (lx + lw / 2, py + 0.985), color=C_AMBER, lw=0.95, style="<|-|>", ms=4.4)
    arrow(ax, (lx + lw / 2, py + 0.575), (lx + lw / 2, py + 0.670), color=C_AMBER, lw=0.95, style="<|-|>", ms=4.4)

    # Bottom card: Decode
    rbox(ax, lx + 0.07, py + 0.055, lw - 0.14, 0.515, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=2)
    ax.text(lx + lw / 2, py + 0.485, "Decode (HBM-BW-bound)", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(lx + lw / 2, py + 0.36, "Scales w/ $C = L + K/2$", ha="center", va="center",
            fontsize=5.95, color=C_INK, zorder=4)

    bar_y2 = py + 0.22
    ax.text(lx + 0.13, bar_y2 + 0.022, "SM", ha="left", va="center", fontsize=5.6, color=T_GRAY, zorder=4)
    ax.add_patch(Rectangle((lx + 0.33, bar_y2), 0.32, 0.046, fc="#FFFFFF", ec=C_GRAY, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 0.33, bar_y2), 0.08, 0.046, fc=C_GRAY, ec="none", zorder=4))
    ax.text(lx + 0.70, bar_y2 + 0.022, "HBM", ha="left", va="center", fontsize=5.6, fontweight="bold", color=T_BLUE, zorder=4)
    ax.add_patch(Rectangle((lx + 0.96, bar_y2), 0.50, 0.046, fc="#FFFFFF", ec=C_BLUE, lw=0.5, zorder=3))
    ax.add_patch(Rectangle((lx + 0.96, bar_y2), 0.45, 0.046, fc=C_BLUE, ec="none", zorder=4))
    ax.text(lx + lw / 2, py + 0.115, "Low opt. $f_D$ saves power", ha="center", va="center",
            fontsize=5.75, color=T_BLUE, zorder=4)

    # Bottom sub-caption (a)
    ax.text(lx + lw / 2, 0.09, "(a) Phase & Clock Asymmetry", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)

    # -----------------------------------------------------------------------
    # Panel (b): APC vs. P->D KV Handoff
    # -----------------------------------------------------------------------
    rbox(ax, rx, py, rw, ph, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    ax.text(rx + rw / 2, py + 1.50, "Warm-Prefix Prompt (Length $\\mathbf{L}$)", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C_INK, zorder=4)

    bar_x, bar_y, bar_w, bar_h = rx + 0.08, py + 1.24, rw - 0.16, 0.18
    hit_w = bar_w * 0.72
    miss_w = bar_w - hit_w
    rbox(ax, bar_x, bar_y, hit_w - 0.015, bar_h, fc=F_TEAL, ec=C_TEAL, lw=0.8, r=0.02, z=2)
    ax.text(bar_x + (hit_w - 0.015) / 2, bar_y + bar_h / 2, "APC Prefix ($\\mathbf{L - L_u}$)",
            ha="center", va="center", fontsize=5.75, fontweight="bold", color=T_TEAL, zorder=4)
    rbox(ax, bar_x + hit_w, bar_y, miss_w, bar_h, fc=F_RED, ec=C_RED, lw=0.8, r=0.02, z=2)
    ax.text(bar_x + hit_w + miss_w / 2, bar_y + bar_h / 2, "$\\mathbf{L_u}$",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=T_RED, zorder=4)

    arrow(ax, (rx + rw / 2, bar_y - 0.01), (rx + rw / 2, py + 1.12), color=C_INK, lw=0.85, ms=4.8)

    # P Engine (APC Hit) -- use <!< in Arial so zero Cmsy10 fallback needed!
    rbox(ax, rx + 0.08, py + 0.80, rw - 0.16, 0.31, fc=F_RED, ec=C_RED, lw=0.85, r=0.03, z=2)
    ax.text(rx + rw / 2, py + 1.01, "Prefill Engine (APC Hit)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_RED, zorder=4)
    ax.text(rx + rw / 2, py + 0.885, "Skips prefix compute ($L_u <\\!\\!< L$)", ha="center", va="center",
            fontsize=5.9, color=C_INK, zorder=4)

    # Full-L KV Handoff Transfer arrow + callout pill
    arrow(ax, (rx + 0.25, py + 0.795), (rx + 0.25, py + 0.385), color=C_RED, lw=1.35, ms=6.0)
    rbox(ax, rx + 0.36, py + 0.44, 1.14, 0.30, fc="#FFF5F5", ec=C_RED, lw=0.8, ls="--", r=0.025, z=3)
    ax.text(rx + 0.93, py + 0.645, "PUT_ASYNC (PCIe/RDMA)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_RED, zorder=4)
    ax.text(rx + 0.93, py + 0.52, "Transfers full-$\\mathbf{L}$ KV!", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=T_RED, zorder=4)

    # D Engine
    rbox(ax, rx + 0.08, py + 0.06, rw - 0.16, 0.31, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.03, z=2)
    ax.text(rx + rw / 2, py + 0.27, "Decode Engine (Stateless PD)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(rx + rw / 2, py + 0.145, "Must pull all $L$ KV blocks", ha="center", va="center",
            fontsize=5.9, color=C_INK, zorder=4)

    # Bottom sub-caption (b)
    ax.text(rx + rw / 2, 0.09, "(b) APC vs. P→D KV Handoff", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)

    save_pdf(fig, "figure/02-background/fig2_llm_dvfs_background.pdf")


# ===========================================================================
# Figure 3: End-to-End RIFT Architecture (Double-Column: 7.000 x 2.35 in)
# ===========================================================================
def build_fig5():
    W, H = 7.000, 2.35
    fig, ax = make_canvas(W, H)

    # -----------------------------------------------------------------------
    # Top Data-Plane Arrow: RIFT Proxy -> vLLM V1 Runtime (NOT from Clients!)
    # Routed cleanly up the Col 1/Col 2 gap above S1 at x=1.35 to y=2.25
    # -----------------------------------------------------------------------
    ax.plot([1.24, 1.35, 1.35, 6.26], [1.43, 1.43, 2.25, 2.25],
            color=C_BLUE, lw=0.9, ls="--", zorder=4)
    arrow(ax, (6.26, 2.25), (6.26, 2.13), color=C_BLUE, lw=0.9, ms=5.0, ls="--")
    rbox(ax, 2.15, 2.185, 2.86, 0.135, fc="#FFFFFF", ec=C_BLUE, lw=0.6, r=0.025, z=5)
    ax.text(3.58, 2.252, "Data Path: /v1/completions · M / P_ONLY / PD Streaming",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=T_BLUE, zorder=6)

    # -----------------------------------------------------------------------
    # Column 1: Clients + RIFT Proxy (x in [0.06, 1.24])
    # -----------------------------------------------------------------------
    rbox(ax, 0.06, 1.65, 1.18, 0.36, fc=F_GRAY, ec=C_GRAY, lw=0.8, r=0.03, z=2)
    ax.text(0.65, 1.895, "Clients", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(0.65, 1.745, "/v1/completions", ha="center", va="center",
            fontsize=6.1, color=C_INK, zorder=4)

    arrow(ax, (0.65, 1.645), (0.65, 1.505), color=C_INK, lw=0.85, ms=4.8)

    # RIFT Proxy (PdStreamSession)
    rbox(ax, 0.06, 0.21, 1.18, 1.285, fc="#EBF5FB", ec=C_BLUE, lw=0.9, r=0.035, z=2)
    rbox(ax, 0.06, 1.195, 1.18, 0.30, fc=C_BLUE, ec=C_BLUE, lw=0.9, r=0.03, z=3)
    ax.text(0.65, 1.40, "RIFT Proxy", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(0.65, 1.27, "PdStreamSession", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color="#D4E6F1", zorder=4)

    proxy_items = [
        (0.915, "16-tok Prefix\nHashing"),
        (0.59,  "M / P_ONLY / PD\nStreaming"),
        (0.27,  "TTFT / TPOT\nTelemetry"),
    ]
    for py_i, txt in proxy_items:
        rbox(ax, 0.12, py_i, 1.06, 0.245, fc="#FFFFFF", ec=C_BLUE, lw=0.6, r=0.02, z=3)
        ax.text(0.65, py_i + 0.122, txt, ha="center", va="center",
                fontsize=5.9, color=C_INK, linespacing=1.12, zorder=4)

    # -----------------------------------------------------------------------
    # Seam [1]: Proxy <-> Control Plane (below data-path knee at y=1.43)
    # -----------------------------------------------------------------------
    arrow(ax, (1.25, 1.29), (1.45, 1.29), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    arrow(ax, (1.25, 0.99), (1.45, 0.99), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, 1.265, 1.07, 0.17, 0.145, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(1.35, 1.142, "S1", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_TEAL, zorder=7)

    # -----------------------------------------------------------------------
    # Column 2: Control Plane (ClusterPolicy) + C++17 Core (x in [1.46, 4.40])
    # -----------------------------------------------------------------------
    cx, cw = 1.46, 2.94

    # Center-Top: Control Plane
    rbox(ax, cx, 0.90, cw, 1.22, fc="#F4FBF9", ec=C_TEAL, lw=0.95, r=0.035, z=2)
    rbox(ax, cx, 1.91, cw, 0.21, fc=C_TEAL, ec=C_TEAL, lw=0.9, r=0.03, z=3)
    ax.text(cx + cw / 2, 2.015, "Control Plane (ClusterPolicy)", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=4)

    # 2x2 Control Modules
    mw, mh = 1.37, 0.435
    rbox(ax, cx + 0.07, 1.425, mw, mh, fc="#FFFFFF", ec=C_TEAL, lw=0.75, r=0.025, z=3)
    ax.text(cx + 0.07 + mw / 2, 1.78, "Slow Loop (6–10 s)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_TEAL, zorder=4)
    ax.text(cx + 0.07 + mw / 2, 1.58,
            "PoolPlanner (Exact Separable DP)\n10 s EWMA · OutputLengthEstimator",
            ha="center", va="center", fontsize=5.8, color=C_INK, linespacing=1.22, zorder=4)

    rbox(ax, cx + 1.50, 1.425, mw, mh, fc="#FFFFFF", ec=C_AMBER, lw=0.75, r=0.025, z=3)
    ax.text(cx + 1.50 + mw / 2, 1.78, "Fast Loop (1 Hz)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_AMBER, zorder=4)
    ax.text(cx + 1.50 + mw / 2, 1.58,
            "BudgetAwareShield · Slack DVFS\nM-Pool Temporal Window",
            ha="center", va="center", fontsize=5.8, color=C_INK, linespacing=1.22, zorder=4)

    rbox(ax, cx + 0.07, 0.945, mw, mh, fc="#FFFFFF", ec=C_BLUE, lw=0.75, r=0.025, z=3)
    ax.text(cx + 0.07 + mw / 2, 1.30, "Microsecond Path", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(cx + 0.07 + mw / 2, 1.10,
            "OnlineScheduler · 2D ($L_u$, $\\hat{K}$) Gate\nPrefixBlockCache (APC-aware)",
            ha="center", va="center", fontsize=5.8, color=C_INK, linespacing=1.22, zorder=4)

    rbox(ax, cx + 1.50, 0.945, mw, mh, fc="#FFFFFF", ec=C_GRAY, lw=0.75, r=0.025, z=3)
    ax.text(cx + 1.50 + mw / 2, 1.30, "Elasticity", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=T_GRAY, zorder=4)
    ax.text(cx + 1.50 + mw / 2, 1.10,
            "TopologyManager\nL1/L2 CuMem Sleep (TP1↔TP2)",
            ha="center", va="center", fontsize=5.8, color=C_INK, linespacing=1.22, zorder=4)

    # Seam [2]: Control Plane <-> C++17 Core
    for ax_x in [cx + 0.55, cx + 2.39]:
        arrow(ax, (ax_x, 0.895), (ax_x, 0.745), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, cx + 0.82, 0.755, 1.30, 0.13, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(cx + 1.47, 0.82, "S2: pybind11 Single-Source ABI", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_TEAL, zorder=7)

    # Center-Bottom: Single-Source C++17 Core (rift._core)
    rbox(ax, cx, 0.21, cw, 0.53, fc=F_TEAL, ec=C_TEAL, lw=0.95, r=0.035, z=2)
    ax.text(cx + cw / 2, 0.645, "Single-Source C++17 Core (rift._core)", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=T_TEAL, zorder=4)

    # Proportional pill widths so BudgetAware Shield has ample breathing room
    core_specs = [
        ("PerfEnergy\nModel",    0.55),
        ("Pool\nPlanner",        0.46),
        ("Online\nScheduler",    0.52),
        ("BudgetAware\nShield",  0.64),
        ("Nvml\nEngine",         0.45),
    ]
    gap = 0.048
    total_w = sum(w for _, w in core_specs) + gap * (len(core_specs) - 1)
    bx = cx + (cw - total_w) / 2
    for label, pw in core_specs:
        rbox(ax, bx, 0.255, pw, 0.30, fc="#FFFFFF", ec=C_TEAL, lw=0.75, r=0.025, z=3)
        ax.text(bx + pw / 2, 0.405, label, ha="center", va="center",
                fontsize=5.8, fontweight="bold", color=C_INK, linespacing=1.15, zorder=4)
        bx += pw + gap

    # -----------------------------------------------------------------------
    # Seam [3]: Control Plane / Core -> Actuator Seam
    # -----------------------------------------------------------------------
    arrow(ax, (4.41, 1.50), (4.60, 1.50), color=C_TEAL, lw=0.9, style="<|-|>", ms=4.6)
    arrow(ax, (4.41, 0.50), (4.60, 0.50), color=C_GRAY, lw=0.9, style="<|-|>", ms=4.6)
    rbox(ax, 4.42, 0.94, 0.17, 0.145, fc=F_TEAL, ec=C_TEAL, lw=0.7, r=0.025, z=6)
    ax.text(4.505, 1.012, "S3", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=T_TEAL, zorder=7)

    # -----------------------------------------------------------------------
    # Column 3: Actuator Seam (x in [4.61, 5.45])
    # -----------------------------------------------------------------------
    ax_c, aw_c = 4.61, 0.84
    rbox(ax, ax_c, 0.21, aw_c, 1.91, fc=F_PANEL, ec=C_GRAY, lw=0.85, r=0.035, z=2)
    rbox(ax, ax_c, 1.91, aw_c, 0.21, fc=C_GRAY, ec=C_GRAY, lw=0.85, r=0.03, z=3)
    ax.text(ax_c + aw_c / 2, 2.015, "Actuator Seam", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#FFFFFF", zorder=4)

    rbox(ax, ax_c + 0.055, 1.00, aw_c - 0.11, 0.84, fc=F_BLUE, ec=C_BLUE, lw=0.85, r=0.025, z=3)
    ax.text(ax_c + aw_c / 2, 1.71, "LiveVllm\nAdapter", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=T_BLUE, linespacing=1.12, zorder=4)
    ax.text(ax_c + aw_c / 2, 1.29, "NVML DVFS\nChunk & Win.\nCuMem Sleep\nKV Handoff",
            ha="center", va="center", fontsize=5.7, color=C_INK, linespacing=1.24, zorder=4)

    rbox(ax, ax_c + 0.055, 0.27, aw_c - 0.11, 0.65, fc=F_GRAY, ec=C_GRAY, lw=0.8, ls="--", r=0.025, z=3)
    ax.text(ax_c + aw_c / 2, 0.74, "DesQueue\nAdapter", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=T_GRAY, linespacing=1.12, zorder=4)
    ax.text(ax_c + aw_c / 2, 0.44, "Parity DES\nDigital Twin\n(1:1 Core)",
            ha="center", va="center", fontsize=5.7, color=T_GRAY, linespacing=1.22, zorder=4)

    arrow(ax, (5.46, 1.78), (5.58, 1.78), color=C_BLUE, lw=0.9, ms=4.8)
    arrow(ax, (5.46, 1.18), (5.58, 1.18), color=C_BLUE, lw=0.9, ms=4.8)

    # -----------------------------------------------------------------------
    # Column 4: vLLM V1 + 4 Physical GPU States (x in [5.59, 6.94])
    # -----------------------------------------------------------------------
    gx, gw = 5.59, 1.35
    rbox(ax, gx, 0.21, gw, 1.91, fc=F_PANEL, ec=C_BLUE, lw=0.9, r=0.035, z=2)

    # vLLM V1 Runtime Header Box
    rbox(ax, gx + 0.05, 1.64, gw - 0.10, 0.43, fc="#EBF5FB", ec=C_BLUE, lw=0.8, r=0.025, z=3)
    ax.text(gx + gw / 2, 1.98, "vLLM V1 Runtime", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=T_BLUE, zorder=4)
    ax.text(gx + gw / 2, 1.78, "RiftV1Scheduler / Worker\nHardened P2pNccl",
            ha="center", va="center", fontsize=5.7, color=C_INK, linespacing=1.2, zorder=4)

    # 4 Physical GPU State Cards with visible P -> D KV transfer indicator
    cards = [
        (1.31, 0.27, F_RED,   C_RED,   T_RED,   "-",  "P Pool · High-freq $\\mathbf{f_P}$",    ""),
        (0.92, 0.27, F_BLUE,  C_BLUE,  T_BLUE,  "-",  "D Pool · Low-freq $\\mathbf{f_D}$",     ""),
        (0.58, 0.27, F_AMBER, C_AMBER, T_AMBER, "-",  "M Pool · $\\mathbf{c_M}\\times\\mathbf{f_M}$ + Win.", ""),
        (0.25, 0.27, F_GRAY,  C_GRAY,  T_GRAY,  "--", "ParkedL1 (~37 W)",            "SleepL2 (TP1↔TP2)"),
    ]
    for cy, ch, fc, ec, tc, ls, line1, line2 in cards:
        rbox(ax, gx + 0.06, cy, gw - 0.12, ch, fc=fc, ec=ec, lw=0.8, ls=ls, r=0.025, z=3)
        if line2:
            ax.text(gx + gw / 2, cy + ch * 0.67, line1, ha="center", va="center",
                    fontsize=6.0, fontweight="bold", color=tc, zorder=4)
            ax.text(gx + gw / 2, cy + ch * 0.28, line2, ha="center", va="center",
                    fontsize=5.65, color=C_INK, zorder=4)
        else:
            ax.text(gx + gw / 2, cy + ch / 2, line1, ha="center", va="center",
                    fontsize=6.0, fontweight="bold", color=tc, zorder=4)

    # Crisp P -> D KV handoff indicator in the dedicated 0.12 in gap between P and D cards
    arrow(ax, (gx + gw / 2 - 0.15, 1.305), (gx + gw / 2 - 0.15, 1.195), color=C_RED, lw=0.95, ms=4.5)
    ax.text(gx + gw / 2 - 0.08, 1.25, "P2pNccl KV", ha="left", va="center",
            fontsize=5.4, fontweight="bold", color=T_RED, zorder=5)

    # -----------------------------------------------------------------------
    # Bottom Legend Strip: 3 Narrow Seams
    # -----------------------------------------------------------------------
    ax.text(W / 2, 0.085,
            "Three Narrow Seams:   [S1] Proxy ↔ Policy Route/Telemetry    ·    [S2] pybind11 Single-Source Core ABI    ·    [S3] Live / DES Actuator Seam",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=T_GRAY, zorder=5)

    save_pdf(fig, "figure/04-design/fig5_rift_architecture.pdf")


# ===========================================================================
# Figure 4: Temporal Window & Dual-Timescale Shield (Single-Column: 3.333 x 2.05 in)
# ===========================================================================
def build_fig6():
    W, H = 3.333, 2.05
    fig, ax = make_canvas(W, H)

    # -----------------------------------------------------------------------
    # Panel (a): Mixed-Pool Temporal Window & Chunk Co-Control
    # -----------------------------------------------------------------------
    ay0, ah0 = 1.18, 0.84
    rbox(ax, 0.04, ay0, W - 0.08, ah0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    # Clock track and Execution block track coordinates
    clk_lo, clk_mid, clk_hi = ay0 + 0.495, ay0 + 0.57, ay0 + 0.645
    blk_y, blk_h = ay0 + 0.065, 0.23

    # Left labels
    ax.text(0.50, (clk_lo + clk_hi) / 2, "Clock\n$\\mathbf{f_M}$", ha="right", va="center",
            fontsize=6.0, fontweight="bold", color=C_INK, linespacing=1.1, zorder=4)
    ax.text(0.50, blk_y + blk_h / 2, "M-Pool\nPhase", ha="right", va="center",
            fontsize=6.0, fontweight="bold", color=C_INK, linespacing=1.1, zorder=4)

    # Key time boundaries (generous width for restored Pure D so on_first_token never touches!)
    t0, t1, t2, t3, t4 = 0.54, 0.96, 1.72, 2.38, 3.22

    # Shaded Temporal Window background (stops cleanly at clk_hi + 0.035 so top text is unobstructed)
    top_line_y = clk_hi + 0.035
    ax.add_patch(Rectangle((t1, ay0 + 0.04), t2 - t1, top_line_y - (ay0 + 0.04),
                           fc="#FFF8E7", ec="none", zorder=1.5))
    ax.plot([t1, t1], [ay0 + 0.045, top_line_y], color=C_RED,   lw=0.65, ls="--", zorder=2.5)
    ax.plot([t2, t2], [ay0 + 0.045, top_line_y], color=C_TEAL,  lw=0.65, ls="--", zorder=2.5)
    ax.plot([t3, t3], [ay0 + 0.045, top_line_y], color=C_AMBER, lw=0.65, ls="--", zorder=2.5)

    # Stepped Clock Waveform
    xs = [t0, t1, t1, t2, t2, t3, t3, t4]
    ys = [clk_lo, clk_lo, clk_hi, clk_hi, clk_lo, clk_lo, clk_mid, clk_mid]
    ax.plot(xs, ys, color=C_BLUE, lw=1.35, zorder=4)
    ax.plot([t1, t2], [clk_hi, clk_hi], color=C_RED,   lw=1.6, zorder=4.5)
    ax.plot([t3, t4], [clk_mid, clk_mid], color=C_AMBER, lw=1.6, zorder=4.5)

    # Clock level & top clear-band labels (zero intersections with vertical dashed lines!)
    ax.text((t0 + t1) / 2, clk_lo + 0.045, "$f_{M,dec}$", ha="center", va="bottom",
            fontsize=5.8, fontweight="bold", color=T_BLUE, zorder=5)
    ax.text((t1 + t2) / 2, top_line_y + 0.025, "admit_decode=False (high $\\mathbf{f_M}$)",
            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=T_RED, zorder=5)
    ax.text((t3 + t4) / 2, top_line_y + 0.025, "Long P → $\\mathbf{c_M}$ fallback",
            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=T_AMBER, zorder=5)

    # Event callouts cleanly centered inside each phase interval between tracks
    mid_y = ay0 + 0.39
    ax.text((t1 + t2) / 2, mid_y, "Short/med P\n(TPOT slack)", ha="center", va="center",
            fontsize=5.55, color=T_RED, linespacing=1.08, zorder=5)
    ax.text((t2 + t3) / 2, mid_y, "on_first_token\n(drop $f_M$)", ha="center", va="center",
            fontsize=5.45, fontweight="bold", color=T_TEAL, linespacing=1.08, zorder=5)
    ax.text((t3 + t4) / 2, mid_y, "Decode-First", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=T_AMBER, zorder=5)

    # Execution Track Blocks
    rbox(ax, t0, blk_y, t1 - t0 - 0.015, blk_h, fc=F_BLUE, ec=C_BLUE, lw=0.75, r=0.02, z=3)
    ax.text((t0 + t1) / 2, blk_y + blk_h / 2, "Pure D", ha="center", va="center",
            fontsize=5.95, fontweight="bold", color=T_BLUE, zorder=4)

    rbox(ax, t1 + 0.01, blk_y, t2 - t1 - 0.02, blk_h, fc=F_RED, ec=C_RED, lw=0.8, r=0.02, z=3)
    ax.text((t1 + t2) / 2, blk_y + blk_h / 2, "Pure P (zero $\\mathbf{\\alpha}$)", ha="center", va="center",
            fontsize=5.95, fontweight="bold", color=T_RED, zorder=4)

    rbox(ax, t2 + 0.01, blk_y, t3 - t2 - 0.02, blk_h, fc=F_BLUE, ec=C_BLUE, lw=0.75, r=0.02, z=3)
    ax.text((t2 + t3) / 2, blk_y + blk_h / 2, "Pure D", ha="center", va="center",
            fontsize=5.95, fontweight="bold", color=T_BLUE, zorder=4)

    seg_w = (t4 - t3 - 0.05) / 4.0
    sub_blocks = [
        (0, F_BLUE,  C_BLUE,  T_BLUE,  "D"),
        (1, F_AMBER, C_AMBER, T_AMBER, "$\\mathbf{c_M}$"),
        (2, F_BLUE,  C_BLUE,  T_BLUE,  "D"),
        (3, F_AMBER, C_AMBER, T_AMBER, "$\\mathbf{c_M}$"),
    ]
    for i, fc, ec, tc, lbl in sub_blocks:
        sx = t3 + 0.015 + i * (seg_w + 0.01)
        rbox(ax, sx, blk_y, seg_w, blk_h, fc=fc, ec=ec, lw=0.7, r=0.015, z=3)
        ax.text(sx + seg_w / 2, blk_y + blk_h / 2, lbl, ha="center", va="center",
                fontsize=5.8, fontweight="bold", color=tc, zorder=4)

    # Bottom sub-caption (a)
    ax.text(W / 2, 1.075, "(a) Mixed-Pool Temporal Window & Chunk Co-Control",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)

    # -----------------------------------------------------------------------
    # Panel (b): Dual-Timescale Margin Separation & 1 Hz Shield
    # -----------------------------------------------------------------------
    by0, bh0 = 0.16, 0.82
    rbox(ax, 0.04, by0, W - 0.08, bh0, fc=F_PANEL, ec=C_BORDER, lw=0.65, r=0.035, z=1)

    px0, px1 = 0.62, 3.22
    py0, py1 = by0 + 0.10, by0 + 0.715

    def map_y(val):
        return py0 + (val - 0.62) / (1.04 - 0.62) * (py1 - py0)

    s0, s1, s2, s3, s4 = px0, 1.24, 1.88, 2.52, px1

    # Stage background bands
    ax.add_patch(Rectangle((s0, py0), s1 - s0, py1 - py0, fc="#F4FBF9", ec="none", zorder=1.5))
    ax.add_patch(Rectangle((s1, py0), s2 - s1, py1 - py0, fc="#FEF9E7", ec="none", zorder=1.5))
    ax.add_patch(Rectangle((s2, py0), s3 - s2, py1 - py0, fc="#FDEDEC", ec="none", zorder=1.5))
    ax.add_patch(Rectangle((s3, py0), s4 - s3, py1 - py0, fc="#FADBD8", ec="none", alpha=0.75, zorder=1.5))

    ax.plot([px0, px0], [py0, py1], color=C_INK, lw=0.7, zorder=3)
    ax.plot([px0, px1], [py0, py0], color=C_INK, lw=0.7, zorder=3)
    for sx in [s1, s2, s3]:
        ax.plot([sx, sx], [py0, py1], color=C_BORDER, lw=0.55, ls=":", zorder=2.5)

    y_slo   = map_y(1.00)
    y_theta = map_y(0.90)
    y_sigma = map_y(0.80)

    ax.plot([px0, px1], [y_slo,   y_slo],   color=C_INK,  lw=0.85, ls="-",  zorder=3)
    ax.plot([px0, px1], [y_theta, y_theta], color=C_RED,  lw=0.8,  ls="--", zorder=3)
    ax.plot([px0, px1], [y_sigma, y_sigma], color=C_TEAL, lw=0.8,  ls="--", zorder=3)

    ax.text(px0 - 0.04, y_slo,   "SLO 1.0",                 ha="right", va="center", fontsize=5.8, fontweight="bold", color=C_INK,  zorder=4)
    ax.text(px0 - 0.04, y_theta, "$\\mathbf{\\theta}$=0.90", ha="right", va="center", fontsize=5.8, fontweight="bold", color=T_RED,  zorder=4)
    ax.text(px0 - 0.04, y_sigma, "$\\mathbf{\\sigma}$=0.80", ha="right", va="center", fontsize=5.8, fontweight="bold", color=T_TEAL, zorder=4)

    # Smooth Latency / SLO trajectory rescued by 1 Hz Shield cascade
    cx_pts = np.array([0.64, 0.92, 1.12, 1.24, 1.56, 1.88, 2.20, 2.52, 2.78, 3.00, 3.18])
    cy_val = np.array([0.79, 0.80, 0.85, 0.91, 0.94, 0.96, 0.965, 0.935, 0.86, 0.81, 0.795])
    cy_pts = map_y(cy_val)
    ax.plot(cx_pts, cy_pts, color=C_BLUE, lw=1.45, zorder=5)
    ax.scatter([1.24], [map_y(0.91)], s=13, color=C_RED, zorder=6)

    # Header cleanly above SLO line
    ax.text(px0 + 0.03, py1 + 0.038,
            "1 Hz Shield Cascade (Margin $\\mathbf{\\theta} - \\mathbf{\\sigma} = \\mathbf{0.10}$)",
            ha="left", va="center", fontsize=6.0, fontweight="bold", color=T_BLUE, zorder=5)

    # Burst label cleanly centered in clear space between theta=0.90 and SLO=1.00 (zero line touch!)
    ax.text(0.98, map_y(0.952), "Burst", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=T_RED, zorder=5)
    arrow(ax, (1.09, map_y(0.942)), (1.20, map_y(0.914)), color=C_RED, lw=0.75, ms=4.0)

    # Stage annotations cleanly below curve and above x-axis
    lbl_y = map_y(0.692)
    stages = [
        ((s0 + s1) / 2, T_TEAL,  "Planner\n6–10 s DP"),
        ((s1 + s2) / 2, T_AMBER, "0-J First\n$\\mathbf{c_M} \\downarrow \\mathbf{512}$"),
        ((s2 + s3) / 2, T_RED,   "Pool L1\n2100 MHz"),
        ((s3 + s4) / 2, T_RED,   "L2/L3: 2520\n+ L1 wake"),
    ]
    for sx_c, tc, txt in stages:
        ax.text(sx_c, lbl_y, txt, ha="center", va="center",
                fontsize=5.65, fontweight="bold", color=tc, linespacing=1.15, zorder=4)

    ax.text(px1, by0 + 0.045, "Time $t$ →", ha="right", va="center",
            fontsize=5.8, color=T_GRAY, zorder=4)

    # Bottom sub-caption (b)
    ax.text(W / 2, 0.055, "(b) Dual-Timescale Margin Separation & 1 Hz Shield",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=5)

    save_pdf(fig, "figure/04-design/fig6_temporal_chunk_window.pdf")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig5()
    build_fig6()
    print("All 4 schematic PDFs generated successfully.")
