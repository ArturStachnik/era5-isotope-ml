#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
05_fig_Moreno_R2_RMSE.py

Reads:
  03_results/01_benchmark_results/benchmark_Moreno_GLOBAL.csv

Writes to:
  04_figures/

Outputs:
  - Fig_External_validation_R2_RMSE.png
  - Fig_External_validation_R2_RMSE.pdf
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import FormatStrFormatter


# --------------------------------------------------------------------------------------
# Paths (repo-stable)
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IN_DIR = PROJECT_ROOT / "03_results" / "01_benchmark_results"
OUT_DIR = PROJECT_ROOT / "04_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IN_CSV = IN_DIR / "benchmark_Moreno_GLOBAL.csv"

# Friendly input check
if not IN_CSV.exists():
    raise FileNotFoundError(
        f"\nMissing required file: {IN_CSV}\n"
        "Needed for: external validation figure (R2/RMSE, Wet/Dry)\n"
        "How to fix: Run 02_model_benchmark.py to generate benchmark_Moreno_GLOBAL.csv\n"
    )


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
MAIN_MODELS = ["ANNUAL_CIRC", "SEASONAL_CIRC", "ANNUAL_CIRC_MET", "SEASONAL_CIRC_MET"]
BASELINES_EXT = ["d18O_DT", "d18O_GSM"]
OUTLIER_EXPERIMENTS = {"d18O_GSM"}

COL_CIRC = "#4C78A8"
COL_MET = "#F2A541"
COL_BASE = "#9E9E9E"


def set_pub_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def pretty_label(s: str) -> str:
    mapping = {"d18O_GSM": "IsoGSM", "d18O_DT": "DT"}
    if s in mapping:
        return mapping[s]
    return s.replace("_", " ")


def is_met(m: str) -> bool:
    return m.endswith("_MET")


def color_for_model(m: str) -> str:
    if m in BASELINES_EXT:
        return COL_BASE
    return COL_MET if is_met(m) else COL_CIRC


def plot_rank_panel(ax, d: pd.DataFrame, metric: str, better: str, title: str) -> None:
    dd = d.dropna(subset=[metric]).copy()

    # Ordering: place worst at top, best at bottom (visual ranking)
    if better == "higher":
        dd = dd.sort_values(metric, ascending=True)
    else:
        dd = dd.sort_values(metric, ascending=False)

    focus = dd[~dd["Experiment"].isin(OUTLIER_EXPERIMENTS)]
    x_focus = focus[metric].values if len(focus) else dd[metric].values

    metric_is_r2 = metric.lower().startswith("r2")

    if metric_is_r2:
        baseline = 0.0
        lo = max(-0.1, float(np.nanmin(x_focus)))
        hi = float(np.nanmax(x_focus))
        span = hi - lo if hi > lo else 0.1
        xlim = (lo - 0.05 * span, hi + 0.05 * span)
    else:
        # Keep the axis comparable across panels (paper-friendly scale)
        baseline = min(2.2, float(np.nanmax(x_focus)))
        rmse_max = min(2.8, float(np.nanmax(x_focus)))
        lo = baseline
        hi = rmse_max
        span = hi - lo if hi > lo else 0.1
        xlim = (lo, hi + 0.05 * span)

    y = np.arange(len(dd))

    for i, row in enumerate(dd.itertuples(index=False)):
        exp = row.Experiment
        xi = getattr(row, metric)

        c = color_for_model(exp)
        lw = 2.2 if exp in MAIN_MODELS else 2.0
        alpha = 0.95 if exp in MAIN_MODELS else 0.65

        x_plot = xi
        arrow = None

        if (exp in OUTLIER_EXPERIMENTS) or (xi < xlim[0]) or (xi > xlim[1]):
            if xi < xlim[0]:
                x_plot = xlim[0]
                arrow = "←"
            elif xi > xlim[1]:
                x_plot = xlim[1]
                arrow = "→"

        ax.hlines(i, baseline, x_plot, linewidth=lw, alpha=alpha, color=c)
        ax.plot(
            x_plot,
            i,
            "o",
            color=c,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.8,
            alpha=alpha,
        )

        if arrow is not None:
            span = xlim[1] - xlim[0]
            if metric_is_r2:
                x_text, ha, txt = xlim[0] + 0.05 * span, "left", f"{arrow} {xi:.2f}"
            else:
                x_text, ha, txt = xlim[1] - 0.05 * span, "right", f" {xi:.2f} {arrow}"

            ax.text(
                x_text,
                i,
                txt,
                va="center",
                ha=ha,
                fontsize=9,
                color="0.25",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.9),
            )

    ax.set_yticks(y)
    ax.set_yticklabels([pretty_label(m) for m in dd["Experiment"]])
    ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.grid(axis="x")

    if metric_is_r2:
        ax.axvline(0, color="0.3", linewidth=1.0, alpha=0.55)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    else:
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def make_figure() -> None:
    mor = pd.read_csv(IN_CSV)

    df = mor[mor["Subset"].isin(["WET_ONDJFM", "DRY_rest"])].copy()

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.2))

    for col, (subset, title) in enumerate([("WET_ONDJFM", "Wet Season"), ("DRY_rest", "Dry Season")]):
        d = df[df["Subset"] == subset].copy()
        keep = MAIN_MODELS + BASELINES_EXT
        d = d[d["Experiment"].isin(keep)]

        plot_rank_panel(axes[0, col], d, "R2", "higher", f"{title} — R²")
        axes[0, col].set_xlabel("R²")

        plot_rank_panel(axes[1, col], d, "RMSE", "lower", f"{title} — RMSE")
        axes[1, col].set_xlabel("RMSE (‰)")

    axes[0, 0].set_ylabel("Model (ranked)")
    axes[1, 0].set_ylabel("Model (ranked)")

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=COL_CIRC,
            label="NAOi+WeMOi",
            markersize=7,
            linewidth=2.2,
            markeredgecolor="white",
            markeredgewidth=0.8,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=COL_MET,
            label="NAOi+WeMOi+T+pcp",
            markersize=7,
            linewidth=2.2,
            markeredgecolor="white",
            markeredgewidth=0.8,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=COL_BASE,
            label="Baselines (DT, IsoGSM)",
            markersize=7,
            linewidth=2.0,
            alpha=0.65,
            markeredgecolor="white",
            markeredgewidth=0.8,
        ),
    ]

    fig.legend(
        handles,
        [h.get_label() for h in handles],
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
    )

    fig.subplots_adjust(top=0.88)
    fig.tight_layout()

    save_both(fig, "Fig_External_validation_R2_RMSE")


if __name__ == "__main__":
    set_pub_style()
    make_figure()