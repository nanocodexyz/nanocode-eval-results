#!/usr/bin/env python3
"""Generate Paradigm-style Terminal-Bench 4.1 (62-task CPU subset) chart directly from eval-results data."""
from __future__ import annotations
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

GREEN = "#00C805"
DARK = "#111111"
SLATE = "#444444"
MUTED = "#6B7280"
GREY_BAR = "#C8CCD0"
BLUE = "#2563EB"
BORDER = "#E3E3E3"
BG = "#FFFFFF"

SERIF = ["Source Serif 4", "Liberation Serif", "DejaVu Serif"]
MONO = ["IBM Plex Mono", "DejaVu Sans Mono", "monospace"]

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "font.family": MONO,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.8,
    "svg.fonttype": "path",
})

def load_stats() -> Tuple[Dict[str, dict], Dict[Tuple[str, str], dict]]:
    pricing = json.load(open(REPO_ROOT / "data/pricing.json"))["models"]
    tasks_data = json.load(open(REPO_ROOT / "data/tasks.json"))
    cpu_tasks = [t["task"] for t in tasks_data["cpu_tasks"]]
    raw_bt = json.load(open(REPO_ROOT / "data/blog_table.json"))
    blog_table = {r["pair_id"]: r for r in (raw_bt["pairs"] if isinstance(raw_bt, dict) else raw_bt)}

    by_pair_task: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    with open(REPO_ROOT / "summary/trials.csv") as f:
        for r in csv.DictReader(f):
            by_pair_task[r["pair_id"]][r["task"]].append(1 if r["outcome"] == "passed" else 0)

    rng = random.Random(42)
    n_boot = 20000
    boot_idx = [[rng.randrange(len(cpu_tasks)) for _ in range(len(cpu_tasks))] for _ in range(n_boot)]

    harbor_token_cpp = {}
    for pair_id, model_key in [("codex-gpt-6.2-astra", "gpt-6.2-astra"), ("codex-gpt-6.2-sol", "gpt-6.2-sol")]:
        row = json.load(open(REPO_ROOT / f"data/harbor/{pair_id}/row.json"))
        m = row["harbor_66_task_metrics"]
        pr = pricing[model_key]
        unc = m["uncached_input_tokens"] - m["cached_input_tokens"]
        cost = (unc * pr["uncached_input_usd"] + m["cached_input_tokens"] * pr["cached_input_usd"] + m["output_tokens"] * pr["output_usd"]) / 1e6
        harbor_token_cpp[pair_id] = cost / m["successes"]

    pair_vecs = {}
    stats = {}
    for p, tmap in by_pair_task.items():
        vec = [sum(tmap[t]) / len(tmap[t]) for t in cpu_tasks]
        pair_vecs[p] = vec
        mean_pct = 100.0 * sum(vec) / len(vec)
        bmeans = sorted(100.0 * sum(vec[i] for i in idxs) / len(cpu_tasks) for idxs in boot_idx)
        lo, hi = bmeans[int(0.025 * n_boot)], bmeans[int(0.975 * n_boot)]
        bt = blog_table[p]
        exp_cpp = bt.get("expected", {}).get("cost_per_pass_usd")
        cpp = harbor_token_cpp.get(p, exp_cpp)
        stats[p] = {"pass_pct": mean_pct, "ci_lo": lo, "ci_hi": hi, "cpp_consistent": cpp, "cpp_published": exp_cpp}

    diffs = {}
    for a, b in [
        ("nanocode-gpt-6.2-astra", "pi-1.8-gpt-6.2-astra"),
        ("nanocode-gpt-6.2-astra", "codex-gpt-6.2-astra"),
        ("nanocode-gpt-6.2-sol", "pi-1.8-gpt-6.2-sol"),
        ("nanocode-gpt-6.2-sol", "codex-gpt-6.2-sol"),
        ("nanocode-claude-opus-5.5", "claude-code-claude-opus-5.5"),
    ]:
        dv = [pair_vecs[a][i] - pair_vecs[b][i] for i in range(len(cpu_tasks))]
        obs = 100.0 * sum(dv) / len(dv)
        bd = sorted(100.0 * sum(dv[i] for i in idxs) / len(cpu_tasks) for idxs in boot_idx)
        diffs[(a, b)] = {"diff": obs, "lo": bd[int(0.025 * n_boot)], "hi": bd[int(0.975 * n_boot)]}

    return stats, diffs

def plot_fig2(out_dir: Path):
    stats, diffs = load_stats()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.5), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.28})
    fig.subplots_adjust(left=0.06, right=0.97, top=0.79, bottom=0.20)

    groups = [
        ("GPT-6.2 Astra", [("Codex*", "codex-gpt-6.2-astra", GREY_BAR, "//"), ("Pi 1.8", "pi-1.8-gpt-6.2-astra", BLUE, None), ("Nanocode", "nanocode-gpt-6.2-astra", GREEN, None)]),
        ("GPT-6.2 Sol", [("Codex*", "codex-gpt-6.2-sol", GREY_BAR, "//"), ("Pi 1.8", "pi-1.8-gpt-6.2-sol", BLUE, None), ("Nanocode", "nanocode-gpt-6.2-sol", GREEN, None)]),
        ("Claude Opus 5.5", [("Claude Code*", "claude-code-claude-opus-5.5", GREY_BAR, "//"), ("Nanocode†", "nanocode-claude-opus-5.5", GREEN, None)]),
    ]

    x_centers = []
    cur = 0.0
    bar_w = 0.26
    for g_label, bars in groups:
        xs = [cur + (i - (len(bars) - 1) / 2.0) * (bar_w + 0.04) for i in range(len(bars))]
        x_centers.append((cur, g_label))
        for x, (lbl, pid, col, hatch) in zip(xs, bars):
            s = stats[pid]
            y = s["pass_pct"]
            yerr = [[y - s["ci_lo"]], [s["ci_hi"] - y]]
            ax1.bar(x, y, width=bar_w, color=col, hatch=hatch, edgecolor=SLATE if hatch else "none", linewidth=0.6, zorder=3)
            ax1.errorbar(x, y, yerr=yerr, fmt="none", ecolor=DARK, elinewidth=1.0, capsize=3, capthick=1.0, zorder=5)
            ax1.text(x, s["ci_hi"] + 1.5, f"{y:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="semibold" if col == GREEN else "normal", color=DARK)
        cur += 1.25

    d_a_c = diffs[("nanocode-gpt-6.2-astra", "codex-gpt-6.2-astra")]
    d_a_p = diffs[("nanocode-gpt-6.2-astra", "pi-1.8-gpt-6.2-astra")]
    d_s_c = diffs[("nanocode-gpt-6.2-sol", "codex-gpt-6.2-sol")]
    d_o_c = diffs[("nanocode-claude-opus-5.5", "claude-code-claude-opus-5.5")]

    ax1.text(x_centers[0][0], 93.0, f"NC vs Pi: {d_a_p['diff']:+.1f} pp [{d_a_p['lo']:+.1f}, {d_a_p['hi']:+.1f}]\nNC vs Codex*: {d_a_c['diff']:+.1f} pp [{d_a_c['lo']:+.1f}, {d_a_c['hi']:+.1f}]", ha="center", va="top", fontsize=6.0, color=SLATE, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor=BORDER))
    ax1.text(x_centers[1][0], 93.0, f"NC vs Codex*: {d_s_c['diff']:+.1f} pp\n95% CI [{d_s_c['lo']:+.1f}, {d_s_c['hi']:+.1f}]", ha="center", va="top", fontsize=6.0, color=SLATE, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor=BORDER))
    ax1.text(x_centers[2][0], 93.0, f"NC vs CC*: {d_o_c['diff']:+.1f} pp\n95% CI [{d_o_c['lo']:+.1f}, {d_o_c['hi']:+.1f}]", ha="center", va="top", fontsize=6.0, color=SLATE, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor=BORDER))

    ax1.set_xticks([c for c, _ in x_centers])
    ax1.set_xticklabels([l for _, l in x_centers], fontsize=8.0, color=DARK)
    ax1.set_ylim(0, 99)
    ax1.set_ylabel("Pass rate (%) — 0% baseline, 95% task-clustered CI", fontsize=7.6, color=SLATE)
    ax1.set_title("A. Pass Rate by Model (310 Trials / Pair)", fontfamily=SERIF, fontsize=10.6, fontweight="semibold", color=DARK, loc="left", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#EFEFEF", linewidth=0.7, zorder=0)
    ax1.set_axisbelow(True)
    ax1.tick_params(colors=SLATE, labelsize=7.6)

    leg_handles = [
        mpatches.Patch(facecolor=GREEN, label="Nanocode (nanoeval)"),
        mpatches.Patch(facecolor=BLUE, label="Pi 1.8 (nanoeval)"),
        mpatches.Patch(facecolor=GREY_BAR, edgecolor=SLATE, hatch="//", label="Codex / Claude Code (Harbor Hub*)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower left", fontsize=6.6, frameon=True, facecolor=BG, edgecolor=BORDER)

    pts = [
        ("NC Sol", "nanocode-gpt-6.2-sol", GREEN, "o", (-14, 16)),
        ("Codex Sol*", "codex-gpt-6.2-sol", GREY_BAR, "s", (8, -18)),
        ("Pi 1.8 Sol", "pi-1.8-gpt-6.2-sol", BLUE, "^", (10, -2)),
        ("Pi 1.8 Astra", "pi-1.8-gpt-6.2-astra", BLUE, "^", (-68, 8)),
        ("Codex Astra*", "codex-gpt-6.2-astra", GREY_BAR, "s", (8, -12)),
        ("NC Astra", "nanocode-gpt-6.2-astra", GREEN, "o", (6, 12)),
        ("NC Opus†", "nanocode-claude-opus-5.5", GREEN, "o", (-46, -24)),
        ("Claude Code Opus*", "claude-code-claude-opus-5.5", GREY_BAR, "s", (-96, -10)),
    ]
    f_x = [stats["nanocode-gpt-6.2-sol"]["cpp_consistent"], stats["pi-1.8-gpt-6.2-astra"]["cpp_consistent"]]
    f_y = [stats["nanocode-gpt-6.2-sol"]["pass_pct"], stats["pi-1.8-gpt-6.2-astra"]["pass_pct"]]
    ax2.plot(f_x, f_y, linestyle="--", color=DARK, linewidth=1.2, alpha=0.7, zorder=2, label="Empirical Pareto frontier (NC Sol → Pi Astra)")

    for lbl, pid, col, mk, offset in pts:
        s = stats[pid]
        x, y = s["cpp_consistent"], s["pass_pct"]
        ax2.scatter([x], [y], s=56, color=col, marker=mk, edgecolor=DARK, linewidth=0.7, zorder=5)
        ax2.annotate(lbl + "\n($" + f"{x:.2f}, {y:.1f}%)", xy=(x, y), xytext=offset, textcoords="offset points", fontsize=6.4, color=DARK, fontweight="semibold" if col == GREEN else "normal")

    ax2.set_xscale("log")
    ax2.set_xlim(1.2, 34)
    ax2.set_xticks([1.5, 2, 3, 5, 10, 20])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "$" + f"{v:g}"))
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_ylim(58, 72.5)
    ax2.set_xlabel("Cost per passing trial (USD, log scale, token × list where available)", fontsize=7.4, color=SLATE)
    ax2.set_ylabel("Pass rate (%) — zoomed scatter (see Panel A for 0% & CIs)", fontsize=7.3, color=SLATE)
    ax2.set_title("B. Pass Rate vs. Cost per Pass", fontfamily=SERIF, fontsize=10.6, fontweight="semibold", color=DARK, loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, color="#EFEFEF", linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.tick_params(colors=SLATE, labelsize=7.6)
    ax2.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor=BG, edgecolor=BORDER)

    rect = mpatches.FancyBboxPatch((0.004, 0.006), 0.992, 0.988, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure, facecolor="none", edgecolor=BORDER, linewidth=1.0, zorder=10)
    fig.patches.append(rect)
    fig.text(0.035, 0.945, "Terminal-Bench 4.1 (62-Task CPU Subset): Accuracy & Cost per Pass", fontfamily=SERIF, fontsize=14.8, fontweight="semibold", color=DARK, va="top")
    fig.text(0.035, 0.892, "4 GPU tasks excluded (not an official split) · No Nanocode-vs-competitor difference is statistically significant at p < 0.05", fontfamily=MONO, fontsize=7.8, color=MUTED, va="top")

    fn = ("*Codex & Claude Code are Harbor Hub rows on different infra (Docker vs. nanoeval ns); Codex uses token × list pricing ($6.57 / $1.64 vs. $6.87 / $1.72 over 66 tasks).\n"
          "†Nanocode Opus 5.5 had 5/310 unfinished slots (counted as failures) and metered spend ($19.80/pass; ~$18–20 list est.). Pi 1.8 Astra ties NC Astra (68.4%) at $6.09 vs. $6.90.")
    fig.text(0.035, 0.088, fn, fontfamily=MONO, fontsize=6.0, color=MUTED, parse_math=False)
    line = plt.Line2D([0.004, 0.996], [0.068, 0.068], transform=fig.transFigure, color=BORDER, linewidth=0.8)
    fig.lines.append(line)
    fig.text(0.035, 0.035, "Data: github.com/nanocodexyz/nanocode-eval-results (62 tasks × 5 repeats)", fontfamily=MONO, fontsize=7.0, color=MUTED, va="center", ha="left")
    fig.text(0.50, 0.035, "20,000-resample task-clustered 95% bootstrap CIs", fontfamily=MONO, fontsize=7.0, color=MUTED, va="center", ha="center")
    fig.text(0.965, 0.035, "scripts/plot_tb41.py", fontfamily=MONO, fontsize=7.0, color=MUTED, va="center", ha="right")

    fig.savefig(out_dir / "fig2-tb41-combined.svg", format="svg")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "charts")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_fig2(args.out)
    print("Generated fig2-tb41-combined.svg in", args.out)

if __name__ == "__main__":
    main()
