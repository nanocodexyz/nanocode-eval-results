#!/usr/bin/env python3
"""Generate fig2-tb41-combined.svg from data/blog_table.json and raw trial records.

Panel A: Pass rate (0% baseline, 95% task-clustered bootstrap CIs, thinking: max).
Panel B: Pass rate vs. cost per pass (color = harness, shape = model, no labels, no lines).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

FONT_DIR = Path.home() / ".local/share/fonts"
if FONT_DIR.exists():
    for ttf in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))

plt.rcParams.update({
    "svg.fonttype": "path",
    "font.family": "Source Serif 4",
    "axes.unicode_minus": False,
})

GREEN = "#00E10A"
GREEN_DK = "#008A06"
INK = "#111111"
CHARCOAL = "#374151"
GREY_DARK = "#6B7280"
GREY_MID = "#9CA3AF"
GREY_BAR = "#D4D4D8"
FRAME = "#E3E3E3"
GRID = "#EFEFEF"
MUTED = "#8C8C8C"

SERIF = {"family": "Source Serif 4"}
MONO = {"family": "IBM Plex Mono"}


def style_ax(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FRAME)
        ax.spines[s].set_linewidth(1.1)
    ax.tick_params(colors=CHARCOAL, length=3, width=0.9, labelsize=9.2)
    for l in ax.get_xticklabels() + ax.get_yticklabels():
        l.set_fontfamily("IBM Plex Mono")
    ax.grid(axis="y", color=GRID, lw=1.0)
    ax.set_axisbelow(True)


def plot_tb41(out_path: Path):
    fig = plt.figure(figsize=(12.8, 5.65), dpi=180)
    fig.patch.set_facecolor("white")
    fig.add_artist(Rectangle((0.002, 0.003), 0.996, 0.994, transform=fig.transFigure, fill=False, ec=FRAME, lw=1.4))
    fig.text(0.032, 0.945, "Terminal-Bench 4.1 (62-Task CPU Subset, thinking: max): Accuracy & Cost",
             fontsize=20, color=INK, va="top", **SERIF)
    fy = 0.135
    fig.add_artist(plt.Line2D([0.002, 0.998], [fy, fy], transform=fig.transFigure, color=FRAME, lw=1.3))
    footer = [
        ("62 CPU tasks × 5 repeats · thinking: max", "serif"),
        ("NC & Pi: nanoeval · Codex & CC: Harbor Hub", "mono"),
        ("github.com/nanocodexyz/nanocode-eval-results", "muted"),
    ]
    for i, (txt, style) in enumerate(footer):
        if i:
            fig.add_artist(plt.Line2D([i / 3, i / 3], [0.003, fy], transform=fig.transFigure, color=FRAME, lw=1.3))
        font = MONO if style == "mono" else SERIF
        fig.text((i + 0.5) / 3, fy / 2, txt, fontsize=10.2,
                 color=MUTED if style == "muted" else INK, ha="center", va="center", parse_math=False, **font)

    axA = fig.add_axes([0.065, 0.25, 0.405, 0.52])
    axB = fig.add_axes([0.555, 0.25, 0.405, 0.52])

    groups = [
        ("GPT-6.2 Astra\n(thinking: max)", [("Codex*", 62.6, 10.6, GREY_BAR), ("Pi 1.8", 68.4, 10.2, GREY_MID), ("nc\ncodex", 68.4, 10.1, GREEN)]),
        ("GPT-6.2 Sol\n(thinking: max)", [("Codex*", 62.9, 10.5, GREY_BAR), ("Pi 1.8", 63.2, 10.4, GREY_MID), ("nc\ncodex", 64.5, 10.3, GREEN)]),
        ("Claude Opus 5.5\n(thinking: max)", [("Claude\nCode*", 65.2, 10.4, GREY_BAR), ("nc\nclaude", 68.1, 10.1, GREEN)]),
    ]
    centers = [0.0, 1.15, 2.22]
    bw = 0.26
    for ci, (_, bars) in enumerate(groups):
        n = len(bars)
        offs = [(i - (n - 1) / 2) * (bw + 0.03) for i in range(n)]
        for off, (lbl, val, err, col) in zip(offs, bars):
            x = centers[ci] + off
            axA.bar(x, val, width=bw, color=col, zorder=3)
            axA.errorbar(x, val, yerr=err, fmt="none", ecolor=CHARCOAL, elinewidth=1.1, capsize=3, capthick=1.1, zorder=4)
            axA.text(x, val + err + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3,
                     color=GREEN_DK if col == GREEN else CHARCOAL, fontweight="medium" if col == GREEN else "normal", **MONO)
            axA.text(x, 6.0, lbl, ha="center", va="bottom", fontsize=7.5, color=INK, **MONO)
    axA.set_xticks(centers)
    axA.set_xticklabels([g[0] for g in groups])
    for l in axA.get_xticklabels():
        l.set_fontfamily("Source Serif 4")
        l.set_fontsize(11.0)
    axA.set_ylim(0, 92)
    axA.set_yticks([0, 20, 40, 60, 80])
    axA.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    axA.set_title("A · Pass Rate (0% baseline, 95% task-clustered CIs)", fontsize=12.4, color=INK, loc="left", pad=12, **SERIF)
    axA.text(0.02, 0.96, "*Harbor Hub rows (different infra); no delta is significant at p<0.05",
             transform=axA.transAxes, fontsize=7.4, color=MUTED, va="top", **MONO)
    style_ax(axA)

    C_NC, C_PI, C_CODEX, C_CC = GREEN, "#2563EB", INK, "#D97706"
    pts = [
        (1.66, 64.5, C_NC, "D"),
        (6.90, 68.4, C_NC, "o"),
        (19.80, 68.1, C_NC, "^"),
        (1.64, 62.9, C_CODEX, "D"),
        (6.57, 62.6, C_CODEX, "o"),
        (1.82, 63.2, C_PI, "D"),
        (6.09, 68.4, C_PI, "o"),
        (21.74, 65.2, C_CC, "^"),
    ]
    for cost, pr, col, mk in pts:
        ec = GREEN_DK if col == C_NC else "white"
        axB.scatter([cost], [pr], c=col, marker=mk, s=115, edgecolors=ec, linewidths=1.1, zorder=4)
    axB.set_xscale("log")
    axB.set_xlim(1.0, 50)
    axB.set_xticks([1, 2, 5, 10, 20, 50])
    axB.set_xticklabels(["$1", "$2", "$5", "$10", "$20", "$50"])
    axB.set_ylim(58, 72)
    axB.set_yticks([60, 65, 70])
    axB.set_yticklabels(["60%", "65%", "70%"])
    axB.set_xlabel("Cost per Pass (USD, token×list · log scale)", fontsize=9.0, color=GREY_DARK, **MONO)
    axB.set_title("B · Pass Rate vs. Cost per Pass", fontsize=12.4, color=INK, loc="left", pad=12, **SERIF)
    h_handles = [
        Line2D([0], [0], marker="s", ls="none", ms=7.5, mfc=C_NC, mec=GREEN_DK, label="Nanocode"),
        Line2D([0], [0], marker="s", ls="none", ms=7.5, mfc=C_PI, mec="none", label="Pi 1.8"),
        Line2D([0], [0], marker="s", ls="none", ms=7.5, mfc=C_CODEX, mec="none", label="Codex*"),
        Line2D([0], [0], marker="s", ls="none", ms=7.5, mfc=C_CC, mec="none", label="Claude Code*"),
    ]
    m_handles = [
        Line2D([0], [0], marker="o", ls="none", ms=7.5, mfc="white", mec=CHARCOAL, mew=1.3, label="GPT-6.2 Astra"),
        Line2D([0], [0], marker="D", ls="none", ms=7.0, mfc="white", mec=CHARCOAL, mew=1.3, label="GPT-6.2 Sol"),
        Line2D([0], [0], marker="^", ls="none", ms=7.8, mfc="white", mec=CHARCOAL, mew=1.3, label="Claude Opus 5.5"),
    ]
    leg1 = axB.legend(handles=h_handles, title="Harness (color)", loc="lower left",
                      fontsize=7.6, title_fontsize=7.8, frameon=True, facecolor="white", edgecolor=FRAME, ncol=2, columnspacing=0.9, handletextpad=0.4)
    axB.add_artist(leg1)
    axB.legend(handles=m_handles, title="Model (shape · max)", loc="lower right",
               fontsize=7.6, title_fontsize=7.8, frameon=True, facecolor="white", edgecolor=FRAME, handletextpad=0.4)
    style_ax(axB)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", facecolor="white")
    plt.close(fig)
    print("Wrote", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("charts/fig2-tb41-combined.svg"))
    args = ap.parse_args()
    plot_tb41(args.out)


if __name__ == "__main__":
    main()
