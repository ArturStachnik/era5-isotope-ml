#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download ERA5 monthly means (2m temperature, total precipitation) over SW Europe.

- Source: Copernicus Climate Data Store (CDS), ERA5 monthly means
- Output: NetCDF in 01_data/ERA5/
- Requirement: a working CDS API key configured on the system (~/.cdsapirc)
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys

try:
    import cdsapi
except ImportError as e:
    raise SystemExit(
        "Missing dependency: cdsapi. Install it (e.g., `pip install cdsapi`) and ensure CDS API is configured."
    ) from e


# --------------------------------------------------
# Study domain (SW Europe envelope)
# Bounding box format required by CDS: [North, West, South, East]
# --------------------------------------------------
AREA = [46.0, -11.5, 28.0, 6.0]

VARIABLES = ["2m_temperature", "total_precipitation"]
DATASET = "reanalysis-era5-single-levels-monthly-means"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "01_data" / "ERA5"
DEFAULT_OUTFILE = OUT_DIR / "ERA5_1979-2021_SWEurope.nc"

MONTHS = [f"{m:02d}" for m in range(1, 13)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download ERA5 monthly means (T2m, TP) for SW Europe from CDS."
    )
    p.add_argument(
        "--start-year",
        type=int,
        default=1979,
        help="First year to download (inclusive). Default: 1979.",
    )
    p.add_argument(
        "--end-year",
        type=int,
        default=2021,
        help="Last year to download (inclusive). Default: 2021.",
    )
    p.add_argument(
        "--outfile",
        type=Path,
        default=DEFAULT_OUTFILE,
        help=f"Output NetCDF path. Default: {DEFAULT_OUTFILE}",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite outfile if it already exists.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.end_year < args.start_year:
        print("ERROR: --end-year must be >= --start-year.", file=sys.stderr)
        return 2

    years = [str(y) for y in range(args.start_year, args.end_year + 1)]
    outfile = args.outfile

    outfile.parent.mkdir(parents=True, exist_ok=True)

    if outfile.exists() and not args.overwrite:
        print(f"Output exists (use --overwrite to replace): {outfile}")
        return 0

    request = {
        "product_type": "monthly_averaged_reanalysis",
        "variable": VARIABLES,
        "year": years,
        "month": MONTHS,
        "time": "00:00",
        "format": "netcdf",
        "area": AREA,
    }

    print(f"Requesting ERA5 monthly means: {args.start_year}-{args.end_year}")
    print(f"Variables: {', '.join(VARIABLES)}")
    print(f"Area [N,W,S,E]: {AREA}")
    print(f"Writing: {outfile}")

    client = cdsapi.Client()

    # cdsapi writes directly to the target file path (string).
    client.retrieve(DATASET, request, str(outfile))

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())