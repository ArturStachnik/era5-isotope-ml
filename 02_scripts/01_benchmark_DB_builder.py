#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build benchmark predictor table for Moreno2021 by appending:
(i) latitude–altitude baseline (DT),
(ii) IsoGSM monthly δ18O,
(iii) ERA5 monthly 2 m temperature and total precipitation.

Expected inputs (NOT included in the repo):
- 01_data/IsoGSM/flxmon.iso-n.nc
- 01_data/ERA5/ERA5_1979-2021_SWEurope.nc
"""

from __future__ import annotations

from pathlib import Path
import calendar
import zipfile

import numpy as np
import pandas as pd
import xarray as xr


# --------------------------------------------------
# Repo-stable paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MORENO_CSV = PROJECT_ROOT / "01_data" / "Moreno2021" / "Moreno2021.csv"
OUT_CSV = PROJECT_ROOT / "03_results" / "00_benchmark_DB" / "Benchmark.csv"

ISOGSM_NC = PROJECT_ROOT / "01_data" / "IsoGSM" / "flxmon.iso-n.nc"
ERA5_NC = PROJECT_ROOT / "01_data" / "ERA5" / "ERA5_1979-2021_SWEurope.nc"


# --------------------------------------------------
# Friendly I/O checks
# --------------------------------------------------

def _require_file(path: Path, what: str, hint: str) -> None:
    if not path.exists():
        msg = (
            f"\nMissing required file: {path}\n"
            f"Needed for: {what}\n"
            f"How to fix: {hint}\n"
        )
        raise FileNotFoundError(msg)


def check_inputs() -> None:
    _require_file(
        MORENO_CSV,
        what="Moreno2021 source table",
        hint="Ensure the file exists at 01_data/Moreno2021/Moreno2021.csv",
    )
    _require_file(
        ISOGSM_NC,
        what="IsoGSM monthly isotope field (δ18O proxy)",
        hint="Download flxmon.iso-n.nc and place it in 01_data/IsoGSM/ (see README in that folder).",
    )
    _require_file(
        ERA5_NC,
        what="ERA5 monthly means (T2m, TP) over SW Europe",
        hint="Run 00_ERA5_downloader.py or download ERA5 monthly means NetCDF to 01_data/ERA5/.",
    )


# --------------------------------------------------
# Time utilities (DD-MM-YYYY format)
# --------------------------------------------------

def parse_dates(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series.astype(str).str.strip(), format="%d-%m-%Y", errors="raise")
    return dt.dt.to_period("M").dt.to_timestamp()


def days_in_month(ts: pd.Timestamp) -> int:
    return calendar.monthrange(int(ts.year), int(ts.month))[1]


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def lon_to_360(lon: np.ndarray) -> np.ndarray:
    lon = lon.astype(float)
    return np.where(lon < 0, lon + 360.0, lon)


def convert_lon_to_0_360(lon: float) -> float:
    lon = float(lon)
    if lon < 0:
        lon += 360.0
    if lon >= 360.0:
        lon = lon % 360.0
    return lon


def as_scalar(da: xr.DataArray) -> float:
    da2 = da.squeeze(drop=True)
    if da2.size == 1:
        return float(da2.values)
    return float(da2.mean().values)


# --------------------------------------------------
# ERA5 opening (NetCDF or ZIP fallback)
# --------------------------------------------------

def _sniff_file_type(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(16)
    if head.startswith(b"CDF") or head.startswith(b"\x89HDF"):
        return "netcdf"
    if head.startswith(b"PK"):
        return "zip"
    if head.startswith(b"GRIB"):
        return "grib"
    if head.lstrip().startswith(b"<"):
        return "html"
    return "unknown"


def _open_netcdf(path: Path) -> xr.Dataset:
    return xr.open_dataset(path, engine="netcdf4")


def open_era5_cache(cache_path: Path) -> xr.Dataset:
    ftype = _sniff_file_type(cache_path)

    if ftype == "netcdf":
        return _open_netcdf(cache_path)

    if ftype == "zip":
        out_dir = cache_path.parent
        with zipfile.ZipFile(cache_path, "r") as z:
            members = z.namelist()
            nc_members = [m for m in members if m.lower().endswith(".nc")]
            if not nc_members:
                raise RuntimeError(f"ZIP has no .nc inside. First entries: {members[:20]}")

            extracted: list[Path] = []
            for m in nc_members:
                p = out_dir / Path(m).name
                if not p.exists():
                    z.extract(m, out_dir)
                    extracted_in_tree = out_dir / m
                    if extracted_in_tree.exists() and extracted_in_tree != p:
                        extracted_in_tree.replace(p)
                extracted.append(p)

        dsets = [_open_netcdf(p) for p in extracted]
        return xr.merge(dsets, compat="no_conflicts", join="outer")

    if ftype == "grib":
        raise RuntimeError("ERA5 cache is GRIB (expected NetCDF). Re-download as NetCDF or install cfgrib/eccodes.")
    if ftype == "html":
        raise RuntimeError("ERA5 cache looks like HTML (likely an error page). Delete and re-download.")
    raise RuntimeError("Unknown ERA5 cache format.")


def standardize_time(ds: xr.Dataset) -> xr.Dataset:
    if "time" not in ds.dims and "time" not in ds.coords:
        if "valid_time" in ds.dims or "valid_time" in ds.coords or "valid_time" in ds.variables:
            ds = ds.rename({"valid_time": "time"})
        else:
            raise KeyError(f"No 'time' or 'valid_time' found. Variables: {list(ds.variables)}")
    if "time" in ds.variables and "time" not in ds.coords:
        ds = ds.set_coords("time")
    return ds


def make_monthly_time_index(ds: xr.Dataset) -> xr.Dataset:
    time = pd.to_datetime(ds["time"].values)
    month_pi = pd.PeriodIndex(time, freq="M")
    ds = ds.assign_coords(month=("time", month_pi))
    return ds.set_index(time="month")


# --------------------------------------------------
# DT predictor
# --------------------------------------------------

def append_dt(df: pd.DataFrame) -> pd.DataFrame:
    df["d18O_DT"] = (
        (-0.013 * (df["Latitude"] ** 2))
        + (0.9507 * df["Latitude"])
        - (0.0037 * df["Altitude"])
        - 22.253
    )
    return df


# --------------------------------------------------
# IsoGSM predictor
# --------------------------------------------------

def append_isogsm(df: pd.DataFrame) -> pd.DataFrame:
    df["_Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    df["_Month"] = df["_Date"].dt.to_period("M").dt.to_timestamp()
    df["_lon360"] = lon_to_360(df["Longitude"].to_numpy(float))

    with xr.open_dataset(ISOGSM_NC, engine="netcdf4") as ds:
        pr = ds["pratesfc"]
        pr18 = ds["prate1sfc"]
        ratio = pr18 / xr.where(pr > 0, pr, np.nan)
        d18o = (ratio - 1.0) * 1000.0

        time_index = pd.to_datetime(d18o["time"].values)
        gsm_month = pd.PeriodIndex(time_index, freq="M").to_timestamp()

        df["d18O_GSM"] = np.nan

        for m in df["_Month"].unique():
            idx = int(np.argmin(np.abs(gsm_month - m)))
            sub = df.index[df["_Month"] == m]

            da = d18o.isel(time=idx).squeeze()

            lats = xr.DataArray(df.loc[sub, "Latitude"].values, dims="points")
            lons = xr.DataArray(df.loc[sub, "_lon360"].values, dims="points")

            vals = da.sel(latitude=lats, longitude=lons, method="nearest").values
            df.loc[sub, "d18O_GSM"] = vals

    return df.drop(columns=["_Date", "_Month", "_lon360"])


# --------------------------------------------------
# ERA5 predictors
# --------------------------------------------------

def append_era5(df: pd.DataFrame) -> pd.DataFrame:
    df["_Date_m"] = parse_dates(df["Date"])
    df["_DaysInMonth"] = df["_Date_m"].apply(days_in_month)

    ds = open_era5_cache(ERA5_NC)
    try:
        ds = standardize_time(ds)
        ds = make_monthly_time_index(ds)

        var_t = "t2m" if "t2m" in ds.data_vars else "2m_temperature"
        var_p = "tp" if "tp" in ds.data_vars else "total_precipitation"

        era5_lons = ds["longitude"].values
        lon_0_360 = (np.nanmin(era5_lons) >= 0.0) and (np.nanmax(era5_lons) > 180.0)

        lats = df["Latitude"].to_numpy(float)
        lons_raw = df["Longitude"].to_numpy(float)
        lons = np.array([convert_lon_to_0_360(x) if lon_0_360 else float(x) for x in lons_raw])

        months_idx = pd.PeriodIndex(df["_Date_m"], freq="M")
        ndays = df["_DaysInMonth"].to_numpy(int)

        T_list: list[float] = []
        P_list: list[float] = []

        for lat, lon, mon, nday in zip(lats, lons, months_idx, ndays):
            sub = ds.sel(latitude=lat, longitude=lon, method="nearest").sel(time=mon)

            t_k = as_scalar(sub[var_t])
            tp_m_per_day = as_scalar(sub[var_p])

            T_list.append(t_k - 273.15)
            P_list.append(tp_m_per_day * 1000.0 * float(nday))

        df["T"] = np.array(T_list, dtype=float)
        df["pcp"] = np.array(P_list, dtype=float)

    finally:
        # Ensure datasets are closed even if something fails mid-loop.
        try:
            ds.close()
        except Exception:
            pass

    return df.drop(columns=["_Date_m", "_DaysInMonth"])


# --------------------------------------------------
# ERA5 cleanup (remove CDS extracted fragments)
# --------------------------------------------------

def cleanup_era5_fragments() -> None:
    era5_dir = ERA5_NC.parent
    for f in era5_dir.glob("data_stream-*.nc"):
        try:
            f.unlink()
        except Exception:
            continue


# --------------------------------------------------
# Main
# --------------------------------------------------

def main() -> None:
    check_inputs()

    df = pd.read_csv(MORENO_CSV)
    df.columns = df.columns.str.strip()

    df = append_dt(df)
    df = append_isogsm(df)
    df = append_era5(df)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cleanup_era5_fragments()
    print(f"Saved benchmark table: {OUT_CSV}")


if __name__ == "__main__":
    main()