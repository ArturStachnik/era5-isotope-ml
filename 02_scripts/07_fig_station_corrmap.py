#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
07_fig_station_corrmap.py

Reads:
  03_results/03_isotopy/Station_Correlations_WetDry_all.csv
  03_results/03_isotopy/IsoGSM_corrmaps_wet.nc
  03_results/03_isotopy/IsoGSM_corrmaps_dry.nc

Writes to:
  04_figures/

Outputs:
  - Fig_station_corrmaps.png
  - Fig_station_corrmaps.pdf

Notes:
  - Background fields: gridded IsoGSM Spearman correlation maps (from 03_isotopy.py).
  - Overlaid points: GNIP station-wise Spearman correlations (Wet/Dry; NAO/WeMO).
  - Dependencies: cartopy, adjustText.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from adjustText import adjust_text


# -----------------------------
# Paths (repo-stable)
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IN_DIR = PROJECT_ROOT / "03_results" / "03_isotopy"

STATION_CSV = IN_DIR / "Station_Correlations_WetDry_all.csv"
GRID_WET_NC = IN_DIR / "IsoGSM_corrmaps_wet.nc"
GRID_DRY_NC = IN_DIR / "IsoGSM_corrmaps_dry.nc"

OUT_DIR = PROJECT_ROOT / "04_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "Fig_station_corrmaps.png"
OUT_PDF = OUT_DIR / "Fig_station_corrmaps.pdf"


# -----------------------------
# Friendly input checks
# -----------------------------
def _require_file(path: Path, what: str, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"\nMissing required file: {path}\n"
            f"Needed for: {what}\n"
            f"How to fix: {hint}\n"
        )


_require_file(
    STATION_CSV,
    what="station correlation table",
    hint="Run 03_isotopy.py to generate Station_Correlations_WetDry_all.csv in 03_results/03_isotopy/",
)
_require_file(
    GRID_WET_NC,
    what="IsoGSM wet-season correlation map",
    hint="Run 03_isotopy.py to generate IsoGSM_corrmaps_wet.nc in 03_results/03_isotopy/",
)
_require_file(
    GRID_DRY_NC,
    what="IsoGSM dry-season correlation map",
    hint="Run 03_isotopy.py to generate IsoGSM_corrmaps_dry.nc in 03_results/03_isotopy/",
)


# -----------------------------
# Plot settings
# -----------------------------
EXTENT = (-10, 5, 35, 45)
VMIN, VMAX = -1.0, 1.0
LEVELS = np.linspace(VMIN, VMAX, 40)

# Labels: keep only the strongest correlations (reduce clutter)
THRESH_LABEL = 0.5
LABEL_FONTSIZE = 7
LABEL_HALO_LW = 1


def bubble_size(r: float) -> float:
    a = min(1.0, abs(float(r)))
    return 18 + 300 * (a**1.3)


def season_mask(df: pd.DataFrame, which: str) -> pd.Series:
    if which == "WET":
        return df["Season"].astype(str).str.contains("Wet", case=False, na=False)
    if which == "DRY":
        return df["Season"].astype(str).str.contains("Dry", case=False, na=False)
    raise ValueError("which must be 'WET' or 'DRY'")


def var_name(index: str) -> str:
    if index == "NAO":
        return "rho_d18O_NAO"
    if index == "WeMO":
        return "rho_d18O_WeMO"
    raise ValueError("index must be 'NAO' or 'WeMO'")


def plot_panel(ax, ds: xr.Dataset, stations: pd.DataFrame, season: str, index: str):
    var = var_name(index)
    if var not in ds:
        raise KeyError(f"Dataset missing variable '{var}'. Found: {list(ds.data_vars)}")

    da = ds[var]

    cf = ax.contourf(
        da["longitude"],
        da["latitude"],
        da,
        levels=LEVELS,
        cmap="RdBu_r",
        vmin=VMIN,
        vmax=VMAX,
        transform=ccrs.PlateCarree(),
        extend="both",
        zorder=1,
    )

    ax.coastlines(resolution="10m", linewidth=1.0, zorder=3)
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())

    ax.set_xticks(np.arange(-10, 6, 5), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(35, 46, 5), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=9)

    st = stations[season_mask(stations, season)].copy()
    if var not in st.columns:
        raise KeyError(f"Station table missing column '{var}'. Found: {list(st.columns)}")

    r = st[var].to_numpy(float)

    ax.scatter(
        st["Lon"].to_numpy(float),
        st["Lat"].to_numpy(float),
        s=np.array([bubble_size(x) for x in r]),
        c=r,
        cmap="RdBu_r",
        vmin=VMIN,
        vmax=VMAX,
        edgecolor="black",
        linewidth=0.5,
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    texts = []
    mask = np.isfinite(r) & (np.abs(r) >= THRESH_LABEL)
    for lon, lat, val in zip(st.loc[mask, "Lon"], st.loc[mask, "Lat"], r[mask]):
        t = ax.text(
            float(lon),
            float(lat),
            f"{val:.2f}",
            fontsize=LABEL_FONTSIZE,
            weight="semibold",
            color="black",
            ha="center",
            va="center",
            transform=ccrs.PlateCarree(),
            zorder=6,
            clip_on=True,
        )
        t.set_path_effects([pe.withStroke(linewidth=LABEL_HALO_LW, foreground="white")])
        texts.append(t)

    if texts:
        adjust_text(
            texts,
            ax=ax,
            arrowprops=dict(arrowstyle="-", color="black", lw=0.1, alpha=0.65),
        )

    season_label = "Wet Season" if season == "WET" else "Dry Season"
    ax.set_title(f"{index} – $\\delta^{{18}}O_{{w}}$ ({season_label})", fontsize=12)

    return cf


def main() -> None:
    stations = pd.read_csv(STATION_CSV)
    stations.columns = [c.strip() for c in stations.columns]

    required_cols = {"Season", "Lon", "Lat", "rho_d18O_NAO", "rho_d18O_WeMO"}
    missing = sorted(required_cols - set(stations.columns))
    if missing:
        raise KeyError(f"Station CSV missing columns: {missing}. Found: {list(stations.columns)}")

    ds_wet = xr.open_dataset(GRID_WET_NC)
    ds_dry = xr.open_dataset(GRID_DRY_NC)

    try:
        fig = plt.figure(figsize=(12, 7.5))
        gs = fig.add_gridspec(2, 2, wspace=0.08, hspace=0.28)
        proj = ccrs.PlateCarree()

        ax1 = fig.add_subplot(gs[0, 0], projection=proj)
        ax2 = fig.add_subplot(gs[0, 1], projection=proj)
        ax3 = fig.add_subplot(gs[1, 0], projection=proj)
        ax4 = fig.add_subplot(gs[1, 1], projection=proj)

        m = plot_panel(ax1, ds_wet, stations, "WET", "NAO")
        plot_panel(ax2, ds_wet, stations, "WET", "WeMO")
        plot_panel(ax3, ds_dry, stations, "DRY", "NAO")
        plot_panel(ax4, ds_dry, stations, "DRY", "WeMO")

        # Shared colorbar
        cax = fig.add_axes([0.92, 0.15, 0.015, 0.70])
        cb = fig.colorbar(m, cax=cax)
        cb.set_label("Spearman ρ", fontsize=11)
        cb.set_ticks([-1, -0.5, 0, 0.5, 1])

        fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
        fig.savefig(OUT_PDF, bbox_inches="tight")
        plt.close(fig)

        print(f"[OK] Saved:\n - {OUT_PNG}\n - {OUT_PDF}")

    finally:
        try:
            ds_wet.close()
        except Exception:
            pass
        try:
            ds_dry.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()