#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_isotopy.py

Writes to:
  03_results/03_isotopy/

Outputs:
  1) Station correlations (seasonal means; Spearman):
     - Wet (ONDJFM) and Dry (AMJJAS)
     - δ18O vs NAO and δ18O vs WeMO
     -> Station_Correlations_WetDry_all.csv

  2) Control-regime counts:
     -> Control_regimes.csv

  3) IsoGSM gridded seasonal Spearman correlation maps:
     -> IsoGSM_corrmaps_wet.nc
     -> IsoGSM_corrmaps_dry.nc
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr


# -----------------------------
# Paths (repo-stable)
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

GNIP_CSV = PROJECT_ROOT / "01_data" / "GNIP" / "GNIP.csv"
ISOGSM_NC = PROJECT_ROOT / "01_data" / "IsoGSM" / "flxmon.iso-n.nc"

OUT_DIR = PROJECT_ROOT / "03_results" / "03_isotopy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CORR_ALL = OUT_DIR / "Station_Correlations_WetDry_all.csv"
OUT_CONTROL = OUT_DIR / "Control_regimes.csv"

OUT_GRID_WET = OUT_DIR / "IsoGSM_corrmaps_wet.nc"
OUT_GRID_DRY = OUT_DIR / "IsoGSM_corrmaps_dry.nc"


# -----------------------------
# Season definition
# -----------------------------
WET_MONTHS = {10, 11, 12, 1, 2, 3}
DRY_MONTHS = {4, 5, 6, 7, 8, 9}


# -----------------------------
# Map domain (figure-ready coverage)
# -----------------------------
MAP_LON_MIN, MAP_LON_MAX = -10.0, 5.0
MAP_LAT_MIN, MAP_LAT_MAX = 35.0, 45.0
MAP_BUFFER_DEG = 3.0
INTERP_RES_DEG = 0.25  # set None to keep native IsoGSM grid


# -----------------------------
# Friendly checks
# -----------------------------
def _require_file(path: Path, what: str, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"\nMissing required file: {path}\n"
            f"Needed for: {what}\n"
            f"How to fix: {hint}\n"
        )


def _require_columns(df: pd.DataFrame, cols: list[str], where: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {where}: {missing}")


def check_inputs() -> None:
    _require_file(
        GNIP_CSV,
        what="GNIP station monthly table",
        hint="Place GNIP.csv at 01_data/GNIP/GNIP.csv.",
    )
    _require_file(
        ISOGSM_NC,
        what="IsoGSM monthly file (flxmon.iso-n.nc)",
        hint="Download flxmon.iso-n.nc and place it in 01_data/IsoGSM/ (see README in that folder).",
    )


# -----------------------------
# GNIP utilities
# -----------------------------
def parse_dates_smart(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    iso_like = s.str.match(r"^\d{4}-\d{2}-\d{2}").mean()
    if iso_like > 0.5:
        return pd.to_datetime(series, errors="coerce", dayfirst=False)
    dt = pd.to_datetime(series, errors="coerce", dayfirst=True)
    if dt.isna().mean() > 0.2:
        dt2 = pd.to_datetime(series, errors="coerce", dayfirst=False)
        if dt2.isna().mean() < dt.isna().mean():
            return dt2
    return dt


def find_station_col(df: pd.DataFrame) -> str:
    candidates = [
        "Sample Site Name",
        "Station", "station",
        "Site", "site",
        "Name", "name",
        "ID", "id",
        "Code", "code",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    lower_map = {c.lower(): c for c in df.columns}
    for key in ["station", "site", "sample site name"]:
        for lc, orig in lower_map.items():
            if key in lc:
                return orig

    raise KeyError("Could not locate a station/site identifier column in GNIP.")


def wet_season_year(month: int, year: int) -> float:
    # ONDJFM: Oct–Dec -> (year+1), Jan–Mar -> year
    if month in (10, 11, 12):
        return float(year + 1)
    if month in (1, 2, 3):
        return float(year)
    return np.nan


def dry_season_year(month: int, year: int) -> float:
    # AMJJAS: assigned to calendar year
    if month in (4, 5, 6, 7, 8, 9):
        return float(year)
    return np.nan


def seasonal_index_timeseries_from_gnip(
    gnip: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Seasonal-mean NAO and WeMO time series derived from GNIP monthly index columns."""
    df = gnip.copy()
    df["Date"] = parse_dates_smart(df["Date"])
    df = df.dropna(subset=["Date", "NAO", "WeMO"])

    df["Year"] = df["Date"].dt.year.astype(int)
    df["Month"] = df["Date"].dt.month.astype(int)

    df["WetYear"] = [wet_season_year(m, y) for m, y in zip(df["Month"].values, df["Year"].values)]
    df["DryYear"] = [dry_season_year(m, y) for m, y in zip(df["Month"].values, df["Year"].values)]

    wet = df[~pd.isna(df["WetYear"])].copy()
    dry = df[~pd.isna(df["DryYear"])].copy()

    nao_wet = wet.groupby("WetYear")["NAO"].mean()
    wemo_wet = wet.groupby("WetYear")["WeMO"].mean()
    nao_dry = dry.groupby("DryYear")["NAO"].mean()
    wemo_dry = dry.groupby("DryYear")["WeMO"].mean()

    nao_wet.index = nao_wet.index.astype(int)
    wemo_wet.index = wemo_wet.index.astype(int)
    nao_dry.index = nao_dry.index.astype(int)
    wemo_dry.index = wemo_dry.index.astype(int)

    return nao_wet, wemo_wet, nao_dry, wemo_dry


def seasonal_station_means(
    df: pd.DataFrame,
    station_col: str,
    date_col: str = "Date",
    d18o_col: str = "d18O",
    nao_col: str = "NAO",
    wemo_col: str = "WeMO",
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df[date_col] = parse_dates_smart(df[date_col])
    df = df.dropna(subset=[date_col, d18o_col, nao_col, wemo_col])

    df["Year"] = df[date_col].dt.year.astype(int)
    df["Month"] = df[date_col].dt.month.astype(int)

    df["Wet_Year"] = [wet_season_year(m, y) for m, y in zip(df["Month"].values, df["Year"].values)]
    df["Dry_Year"] = [dry_season_year(m, y) for m, y in zip(df["Month"].values, df["Year"].values)]

    df["is_wet"] = ~pd.isna(df["Wet_Year"])
    df["is_dry"] = ~pd.isna(df["Dry_Year"])

    def _agg(sub: pd.DataFrame, year_col: str, label: str) -> pd.DataFrame:
        out = (
            sub.groupby([station_col, year_col])
            .agg(
                d18O_season=(d18o_col, "mean"),
                NAO_season=(nao_col, "mean"),
                WeMO_season=(wemo_col, "mean"),
                Lat=(lat_col, "first"),
                Lon=(lon_col, "first"),
            )
            .reset_index()
            .rename(columns={year_col: "SeasonYear"})
        )
        out["Season"] = label
        return out

    wet = _agg(df[df["is_wet"]].dropna(subset=["Wet_Year"]), "Wet_Year", "Wet_ONDJFM")
    dry = _agg(df[df["is_dry"]].dropna(subset=["Dry_Year"]), "Dry_Year", "Dry_AMJJAS")
    return wet, dry


def station_correlations(season_df: pd.DataFrame, station_col: str, min_years: int = 5) -> pd.DataFrame:
    out = []
    for station, g in season_df.groupby(station_col):
        n_years = int(g["SeasonYear"].nunique())
        if n_years < min_years:
            continue

        rho_nao, p_nao = spearmanr(g["d18O_season"], g["NAO_season"])
        rho_wemo, p_wemo = spearmanr(g["d18O_season"], g["WeMO_season"])

        out.append({
            station_col: station,
            "Season": g["Season"].iloc[0],
            "N_years": n_years,
            "rho_d18O_NAO": float(rho_nao) if rho_nao is not None else np.nan,
            "p_d18O_NAO": float(p_nao) if p_nao is not None else np.nan,
            "rho_d18O_WeMO": float(rho_wemo) if rho_wemo is not None else np.nan,
            "p_d18O_WeMO": float(p_wemo) if p_wemo is not None else np.nan,
            "Lat": float(g["Lat"].iloc[0]),
            "Lon": float(g["Lon"].iloc[0]),
        })

    return pd.DataFrame(out)


def classify_control(df: pd.DataFrame, thr: float = 0.25) -> pd.Series:
    cats = []
    for _, row in df.iterrows():
        rN = row["rho_d18O_NAO"]
        rW = row["rho_d18O_WeMO"]
        aN, aW = abs(rN), abs(rW)

        if aN < thr and aW < thr:
            cats.append("Weakly linked")
        elif aN >= thr and aW >= thr and abs(aN - aW) < 0.1:
            cats.append("Mixed control")
        elif aN > aW and aN >= thr:
            cats.append("NAOi dominated")
        elif aW > aN and aW >= thr:
            cats.append("WeMOi dominated")
        else:
            cats.append("Weakly linked")

    return pd.Series(cats, index=df.index)


# -----------------------------
# IsoGSM utilities
# -----------------------------
def open_isogsm(path: Path) -> xr.Dataset:
    try:
        return xr.open_dataset(path, engine="netcdf4")
    except Exception:
        return xr.open_dataset(path, engine="scipy")


def compute_isogsm_d18o(ds: xr.Dataset) -> xr.DataArray:
    # Use monthly-integrated precip rates (units conversion as in your original workflow).
    pr = ds["pratesfc"] * 60 * 60 * 24 * 30.0
    pr = pr.where(pr > 1.0, np.nan)

    pr18 = ds["prate1sfc"] * 60 * 60 * 24 * 30.0
    pr18 = pr18.where(pr18 > 1.0, np.nan)

    d18o = ((pr18 / pr) - 1.0) * 1000.0
    d18o.name = "d18O_iso"
    return d18o


def lon_0_360_to_pm180(da: xr.DataArray) -> xr.DataArray:
    lon = da["longitude"]
    lon_pm = ((lon + 180.0) % 360.0) - 180.0
    da = da.assign_coords(longitude=lon_pm)
    return da.sortby("longitude")


def subset_sweurope(d18o: xr.DataArray) -> xr.DataArray:
    lon_min = MAP_LON_MIN - MAP_BUFFER_DEG
    lon_max = MAP_LON_MAX + MAP_BUFFER_DEG
    lat_min = MAP_LAT_MIN - MAP_BUFFER_DEG
    lat_max = MAP_LAT_MAX + MAP_BUFFER_DEG

    d18o = lon_0_360_to_pm180(d18o)
    d18o = d18o.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))
    d18o = d18o.sel(time=slice("1979-01-01", "2021-12-01"))
    return d18o


def seasonal_mean_wet(da: xr.DataArray) -> xr.DataArray:
    da = da.sel(time=da["time"].dt.month.isin(sorted(WET_MONTHS)))
    months = da["time"].dt.month
    years = da["time"].dt.year
    season_year = xr.where(months >= 10, years + 1, years)
    da = da.assign_coords(season_year=("time", season_year.data))
    out = da.groupby("season_year").mean("time")
    return out.rename({"season_year": "year"})


def seasonal_mean_dry(da: xr.DataArray) -> xr.DataArray:
    da = da.sel(time=da["time"].dt.month.isin(sorted(DRY_MONTHS)))
    return da.groupby("time.year").mean("time")


def spearman_corr_map(y: xr.DataArray, x: xr.DataArray) -> xr.DataArray:
    """Spearman correlation along 'year' dimension for each grid cell."""
    y2, x2 = xr.align(y, x, join="inner")

    def _rho(a: np.ndarray, b: np.ndarray) -> float:
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 5:
            return np.nan
        return float(spearmanr(a[m], b[m]).correlation)

    rho = xr.apply_ufunc(
        _rho,
        y2,
        x2,
        input_core_dims=[["year"], ["year"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    return rho


def maybe_interp_map(ds: xr.Dataset) -> xr.Dataset:
    if INTERP_RES_DEG is None:
        return ds

    lat0 = float(ds["latitude"].min())
    lat1 = float(ds["latitude"].max())
    lon0 = float(ds["longitude"].min())
    lon1 = float(ds["longitude"].max())

    new_lat = np.arange(lat0, lat1 + 0.5 * INTERP_RES_DEG, INTERP_RES_DEG)
    new_lon = np.arange(lon0, lon1 + 0.5 * INTERP_RES_DEG, INTERP_RES_DEG)

    return ds.interp(latitude=new_lat, longitude=new_lon, method="linear")


def compute_isogsm_outputs(
    isogsm_file: Path,
    nao_wet: pd.Series,
    wemo_wet: pd.Series,
    nao_dry: pd.Series,
    wemo_dry: pd.Series,
) -> tuple[xr.Dataset, xr.Dataset]:
    with open_isogsm(isogsm_file) as ds:
        d18o = subset_sweurope(compute_isogsm_d18o(ds))

        d18o_wet = seasonal_mean_wet(d18o)  # dims: year, lat, lon
        d18o_dry = seasonal_mean_dry(d18o)  # dims: year, lat, lon

        x_nao_wet = xr.DataArray(nao_wet, dims=("year",), coords={"year": nao_wet.index.values})
        x_wemo_wet = xr.DataArray(wemo_wet, dims=("year",), coords={"year": wemo_wet.index.values})
        x_nao_dry = xr.DataArray(nao_dry, dims=("year",), coords={"year": nao_dry.index.values})
        x_wemo_dry = xr.DataArray(wemo_dry, dims=("year",), coords={"year": wemo_dry.index.values})

        rho_wet_nao = spearman_corr_map(d18o_wet, x_nao_wet).rename("rho_d18O_NAO")
        rho_wet_wemo = spearman_corr_map(d18o_wet, x_wemo_wet).rename("rho_d18O_WeMO")
        rho_dry_nao = spearman_corr_map(d18o_dry, x_nao_dry).rename("rho_d18O_NAO")
        rho_dry_wemo = spearman_corr_map(d18o_dry, x_wemo_dry).rename("rho_d18O_WeMO")

        ds_wet = xr.Dataset({"rho_d18O_NAO": rho_wet_nao, "rho_d18O_WeMO": rho_wet_wemo})
        ds_dry = xr.Dataset({"rho_d18O_NAO": rho_dry_nao, "rho_d18O_WeMO": rho_dry_wemo})

        ds_wet = maybe_interp_map(ds_wet)
        ds_dry = maybe_interp_map(ds_dry)

        return ds_wet, ds_dry


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    check_inputs()

    try:
        gnip = pd.read_csv(GNIP_CSV)
    except Exception as e:
        raise RuntimeError(f"Could not read GNIP CSV: {GNIP_CSV}\n{e}") from e

    gnip.columns = [c.strip() for c in gnip.columns]
    station_col = find_station_col(gnip)

    _require_columns(
        gnip,
        cols=["Date", "d18O", "NAO", "WeMO", "Latitude", "Longitude"],
        where="GNIP.csv",
    )

    # (1) Station correlations and control regimes
    wet_means, dry_means = seasonal_station_means(gnip, station_col=station_col)
    wet_corr = station_correlations(wet_means, station_col=station_col, min_years=5)
    dry_corr = station_correlations(dry_means, station_col=station_col, min_years=5)

    pd.concat([wet_corr, dry_corr], ignore_index=True).to_csv(OUT_CORR_ALL, index=False)

    wet_corr["Control"] = classify_control(wet_corr, thr=0.25)
    dry_corr["Control"] = classify_control(dry_corr, thr=0.25)

    order = ["NAOi dominated", "WeMOi dominated", "Mixed control", "Weakly linked"]
    wet_counts = wet_corr["Control"].value_counts().reindex(order, fill_value=0)
    dry_counts = dry_corr["Control"].value_counts().reindex(order, fill_value=0)

    pd.DataFrame({
        "Control Regime": order,
        "n Wet Season": wet_counts.values,
        "n Dry Season": dry_counts.values,
    }).to_csv(OUT_CONTROL, index=False)

    # (2) IsoGSM correlation maps (background fields for figures)
    nao_wet, wemo_wet, nao_dry, wemo_dry = seasonal_index_timeseries_from_gnip(gnip)

    ds_wet, ds_dry = compute_isogsm_outputs(ISOGSM_NC, nao_wet, wemo_wet, nao_dry, wemo_dry)
    ds_wet.to_netcdf(OUT_GRID_WET)
    ds_dry.to_netcdf(OUT_GRID_DRY)

    print(f"Saved: {OUT_CORR_ALL.name}, {OUT_CONTROL.name}, {OUT_GRID_WET.name}, {OUT_GRID_DRY.name}")


if __name__ == "__main__":
    main()