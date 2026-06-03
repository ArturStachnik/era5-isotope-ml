#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_fig_feature_importance.py

Reads:
  03_results/01_benchmark_results/feature_importance_GNIP.csv

Writes to:
  04_figures/

Outputs:
  - Fig_Feature_importance_matrix.png
  - Fig_Feature_importance_matrix.pdf

Notes:
  - Values are permutation importance expressed as ΔRMSE (higher = more important).
  - Separate panels for Wet (ONDJFM) and Dry (AMJJAS).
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

IN_CSV = IN_DIR / "feature_importance_GNIP.csv"

# Friendly input check
if not IN_CSV.exists():
    raise FileNotFoundError(
        f"\nMissing required file: {IN_CSV}\n"
        "Needed for: feature importance figure (ΔRMSE heatmap)\n"
        "How to fix: Run 02_model_benchmark.py to generate feature_importance_GNIP.csv\n"
    )


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
MODEL_ORDER = ["ANNUAL_CIRC", "SEASONAL_CIRC", "ANNUAL_CIRC_MET", "SEASONAL_CIRC_MET"]
FEATURE_ORDER = ["Latitude", "Longitude", "Altitude", "NAO", "WeMO", "T", "pcp"]
FEATURE_LABEL_MAP = {"NAO": "NAOi", "WeMO": "WeMOi"}


def set_pub_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved:\n - {png}\n - {pdf}")


def main() -> None:
    set_pub_style()

    df = pd.read_csv(IN_CSV)

    required = {"Model", "Season", "Feature", "MeanDeltaRMSE"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"CSV missing columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()
    df["Season"] = df["Season"].astype(str).str.upper().str.strip()
    df["Model"] = df["Model"].astype(str).str.strip()
    df["Feature"] = df["Feature"].astype(str).str.strip()

    df = df[df["Model"].isin(MODEL_ORDER)].copy()
    if df.empty:
        raise ValueError("No rows remain after filtering to MODEL_ORDER.")

    mats = {}
    for season in ["WET", "DRY"]:
        d = df[df["Season"] == season].copy()
        mat = (
            d.pivot_table(
                index="Feature",
                columns="Model",
                values="MeanDeltaRMSE",
                aggfunc="mean",
            )
            .reindex(index=FEATURE_ORDER, columns=MODEL_ORDER)
        )
        mats[season] = mat

    all_vals = np.concatenate([mats["WET"].to_numpy().ravel(), mats["DRY"].to_numpy().ravel()])
    finite = all_vals[np.isfinite(all_vals)]
    vmin = 0.0
    vmax = float(np.nanmax(finite)) if finite.size else 1.0

    # Matplotlib >=3.7: prefer mpl.colormaps over mpl.cm.get_cmap (deprecated)
    cmap = mpl.colormaps.get_cmap("viridis").copy()
    cmap.set_bad("white")

    fig = plt.figure(figsize=(13.0, 6.0))
    gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[1, 1, 0.05], wspace=0.28)

    ax_wet = fig.add_subplot(gs[0, 0])
    ax_dry = fig.add_subplot(gs[0, 1], sharey=ax_wet)
    cax = fig.add_subplot(gs[0, 2])

    fig.subplots_adjust(left=0.09, right=0.93, top=0.92, bottom=0.15)

    axes = [ax_wet, ax_dry]
    titles = ["Wet Season", "Dry Season"]

    im = None
    for ax, season, title in zip(axes, ["WET", "DRY"], titles):
        mat = mats[season]
        data = np.ma.masked_invalid(mat.to_numpy(float))

        im = ax.imshow(data, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)

        ax.set_xticks(np.arange(len(mat.columns)))
        ax.set_xticklabels(
            [c.replace("_", " ") for c in mat.columns],
            rotation=40,
            ha="right",
            rotation_mode="anchor",
        )

        ylabels = [FEATURE_LABEL_MAP.get(f, f) for f in mat.index]
        ax.set_yticks(np.arange(len(mat.index)))
        ax.set_yticklabels(ylabels)

        ax.set_title(title, pad=10)

        ax.set_xticks(np.arange(-0.5, len(mat.columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(mat.index), 1), minor=True)
        ax.grid(which="minor", color="0.85", linewidth=0.6)
        ax.tick_params(which="minor", bottom=False, left=False)

        for i in range(len(mat.index)):
            for j in range(len(mat.columns)):
                val = mat.iloc[i, j]
                if np.isfinite(val):
                    txt_color = "white" if val > 1.0 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=txt_color)

        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.setp(ax_dry.get_yticklabels(), visible=False)

    cbar = fig.colorbar(
        im,
        cax=cax,
        orientation="vertical",
        shrink=0.78,
        aspect=40,
        ticks=np.linspace(vmin, vmax, 6),
    )
    cbar.set_label("Permutation importance\n(ΔRMSE)", rotation=270, va="bottom", labelpad=15, fontsize=10)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cbar.ax.tick_params(labelsize=9)

    save_both(fig, "Fig_Feature_importance_matrix")


if __name__ == "__main__":
    main()