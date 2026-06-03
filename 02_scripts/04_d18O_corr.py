#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
04_d18O_corr.py

Writes to:
  03_results/03_isotopy/

Outputs:
  - GNIP Spearman correlations between δ18O and key variables
    computed over pooled observations for:
      * Annual
      * Wet season (ONDJFM)
      * Dry season (AMJJAS)

  -> GNIP_Spearman_Annual_Wet_Dry.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

# -----------------------------
# Paths (repo-stable)
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GNIP_CSV = PROJECT_ROOT / "01_data" / "GNIP" / "GNIP.csv"

OUT_DIR = PROJECT_ROOT / "03_results" / "03_isotopy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CORR = OUT_DIR / "GNIP_Spearman_Annual_Wet_Dry.csv"

# -----------------------------
# Friendly input check
# -----------------------------
if not GNIP_CSV.exists():
    raise FileNotFoundError(
        f"\nMissing required file: {GNIP_CSV}\n"
        "Needed for: GNIP Spearman correlation analysis\n"
        "How to fix: Place GNIP.csv at 01_data/GNIP/GNIP.csv\n"
    )

# ============================================================
# Load GNIP
# ============================================================
df = pd.read_csv(GNIP_CSV)

# Parse date
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year

# Rename for safety (explicit, no-op if already consistent)
df = df.rename(
    columns={
        "d18O": "d18O",
        "NAO": "NAOi",
        "WeMO": "WeMOi",
        "T": "T",
        "pcp": "pcp",
        "Altitude": "Altitude",
    }
)

# ============================================================
# Define seasons
# ============================================================
WET_MONTHS = [10, 11, 12, 1, 2, 3]  # ONDJFM
DRY_MONTHS = [4, 5, 6, 7, 8, 9]     # AMJJAS


def subset_period(data: pd.DataFrame, period: str) -> pd.DataFrame:
    if period == "Annual":
        return data.copy()
    if period == "Wet":
        return data[data["Month"].isin(WET_MONTHS)]
    if period == "Dry":
        return data[data["Month"].isin(DRY_MONTHS)]
    raise ValueError(f"Unknown period: {period}")


# ============================================================
# Variables to correlate
# ============================================================
pairs = [
    ("d18O", "NAOi"),
    ("d18O", "WeMOi"),
    ("d18O", "T"),
    ("d18O", "pcp"),
    ("d18O", "Altitude"),
]

periods = ["Annual", "Wet", "Dry"]
results = []

# ============================================================
# Compute Spearman correlations
# ============================================================
for period in periods:
    df_period = subset_period(df, period)

    for var1, var2 in pairs:
        sub = df_period[[var1, var2]].dropna()

        if len(sub) >= 5:
            rho, pval = spearmanr(sub[var1], sub[var2])
        else:
            rho, pval = np.nan, np.nan

        results.append(
            {
                "Period": period,
                "Variable_1": var1,
                "Variable_2": var2,
                "N": len(sub),
                "Spearman_rho": rho,
                "p_value": pval,
            }
        )

# ============================================================
# Save
# ============================================================
df_out = pd.DataFrame(results)
df_out.to_csv(OUT_CORR, index=False)

print("✔ Spearman correlations saved to:")
print(OUT_CORR)