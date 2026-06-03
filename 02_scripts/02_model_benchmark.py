#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02_model_benchmark.py

- Trains RF models on GNIP (internal station-wise temporal holdout metrics)
- Fits final models on full GNIP and saves .pkl
- Benchmarks against Moreno dataset (ALL / WET / DRY), including DT + IsoGSM baselines
- Computes permutation importance (ΔRMSE) on full GNIP, split by season (WET/DRY)

Outputs (03_results/01_benchmark_results/):
  1) training_summary_stationtime_models.csv
  2) benchmark_Moreno_GLOBAL.csv
  3) feature_importance_GNIP.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, make_scorer
from sklearn.inspection import permutation_importance

# Optional scipy (keeps logs clean if missing)
try:
    from scipy.stats import spearmanr
    from scipy.stats import ConstantInputWarning
except Exception:  # pragma: no cover
    spearmanr = None
    ConstantInputWarning = None


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GNIP_FILE = PROJECT_ROOT / "01_data" / "GNIP" / "GNIP.csv"
MORENO_FILE = PROJECT_ROOT / "03_results" / "00_benchmark_DB" / "Benchmark.csv"

RANDOM_STATE = 42
N_ESTIMATORS = 500

MIN_STATION_N = 10   # stations with fewer rows are excluded from internal split
TEST_FRAC = 0.20     # last 20% per station used as internal test

WET_MONTHS = {10, 11, 12, 1, 2, 3}

# Permutation importance
PI_N_REPEATS = 30
PI_RANDOM_STATE = 42

OUT_BENCH_DIR = PROJECT_ROOT / "03_results" / "01_benchmark_results"
OUT_MODEL_DIR = PROJECT_ROOT / "03_results" / "02_models"
OUT_BENCH_DIR.mkdir(parents=True, exist_ok=True)
OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Friendly I/O checks
# --------------------------------------------------------------------------------------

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
        GNIP_FILE,
        what="GNIP training dataset",
        hint="Place GNIP.csv at 01_data/GNIP/GNIP.csv (or export it from GNIP/IAEA workflow).",
    )
    _require_file(
        MORENO_FILE,
        what="Moreno benchmark table (built by 01_benchmark_DB_builder.py)",
        hint="Run 01_benchmark_DB_builder.py to generate 03_results/00_benchmark_DB/Benchmark.csv",
    )


# --------------------------------------------------------------------------------------
# Column normalization
# --------------------------------------------------------------------------------------

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    colmap = {}
    lower = {c.lower(): c for c in df.columns}

    for key, targets in [
        ("Latitude",  ["latitude", "lat"]),
        ("Longitude", ["longitude", "lon", "long"]),
        ("Altitude",  ["altitude", "elevation", "elev", "alt"]),
    ]:
        for t in targets:
            if t in lower:
                colmap[lower[t]] = key
                break

    for key, targets in [
        ("NAO", ["nao"]),
        ("WeMO", ["wemo", "wemoi", "wemo_index"]),
        ("T", ["t", "temp", "temperature"]),
        ("pcp", ["pcp", "precip", "precipitation", "ppt"]),
    ]:
        for t in targets:
            if t in lower:
                colmap[lower[t]] = key
                break

    for key, targets in [
        ("d18O", ["d18o"]),
        ("d18O_obs", ["d18o_obs", "d18o_observed", "obs_d18o"]),
        ("d18O_DT", ["d18o_dt", "dt_d18o"]),
        ("d18O_GSM", ["d18o_gsm", "gsm_d18o"]),
    ]:
        for t in targets:
            if t in lower:
                colmap[lower[t]] = key
                break

    if "date" in lower:
        colmap[lower["date"]] = "Date"

    return df.rename(columns=colmap)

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

def ensure_month_and_season(df: pd.DataFrame) -> pd.DataFrame:
    if "Date" not in df.columns:
        raise KeyError("Missing Date column after normalization.")
    out = df.copy()
    out["Date"] = parse_dates_smart(out["Date"])
    if out["Date"].isna().all():
        raise ValueError("Could not parse Date column.")
    out["Month"] = out["Date"].dt.month
    out["Season"] = np.where(out["Month"].isin(list(WET_MONTHS)), "WET", "DRY")
    return out

def choose_obs_col(moreno: pd.DataFrame) -> str:
    if "d18O_obs" in moreno.columns:
        return "d18O_obs"
    if "d18O" in moreno.columns:
        return "d18O"
    raise KeyError("Moreno must contain observed d18O as d18O_obs or d18O.")

def find_station_col(gnip: pd.DataFrame) -> str:
    candidates = ["Station", "station", "Site", "site", "Name", "name", "ID", "id", "Code", "code"]
    for c in candidates:
        if c in gnip.columns:
            return c
    lower_map = {c.lower(): c for c in gnip.columns}
    for key in ["station", "site"]:
        for lc, orig in lower_map.items():
            if key in lc:
                return orig
    raise KeyError("Could not find a station/site identifier column in GNIP.")

def require_columns(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for {context}: {missing}")


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def safe_r2(y_true, y_pred) -> float:
    try:
        if len(y_true) < 2:
            return np.nan
        return float(r2_score(y_true, y_pred))
    except Exception:
        return np.nan

def safe_spearman(y_true, y_pred) -> float:
    if spearmanr is None:
        return np.nan
    try:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        if y_true.size < 2:
            return np.nan
        if (np.nanmax(y_true) - np.nanmin(y_true)) == 0.0:
            return np.nan
        if (np.nanmax(y_pred) - np.nanmin(y_pred)) == 0.0:
            return np.nan

        import warnings
        if ConstantInputWarning is not None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConstantInputWarning)
                r = spearmanr(y_true, y_pred).correlation
        else:
            r = spearmanr(y_true, y_pred).correlation

        return float(r) if r is not None else np.nan
    except Exception:
        return np.nan

def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"N": 0, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "Spearman": np.nan, "Bias": np.nan}
    return {
        "N": int(len(y_true)),
        "RMSE": rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": safe_r2(y_true, y_pred),
        "Spearman": safe_spearman(y_true, y_pred),
        "Bias": float(np.mean(y_pred - y_true)),
    }


# --------------------------------------------------------------------------------------
# Model training
# --------------------------------------------------------------------------------------

def train_rf(train_df: pd.DataFrame, features: list[str]) -> RandomForestRegressor:
    m = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    m.fit(train_df[features], train_df["d18O"])
    return m


# --------------------------------------------------------------------------------------
# Split: station-wise temporal holdout
# --------------------------------------------------------------------------------------

def station_time_split(df: pd.DataFrame, station_col: str, date_col: str, test_frac: float = TEST_FRAC):
    df = df.dropna(subset=[station_col, date_col]).copy()
    df = df.sort_values([station_col, date_col])

    counts = df[station_col].value_counts()
    keep = counts[counts >= MIN_STATION_N].index
    df = df[df[station_col].isin(keep)].copy()

    train_idx, test_idx = [], []
    for _, g in df.groupby(station_col):
        g = g.sort_values(date_col)
        n = len(g)
        n_test = max(1, int(np.ceil(test_frac * n)))
        cut = n - n_test
        train_idx.extend(g.iloc[:cut].index.tolist())
        test_idx.extend(g.iloc[cut:].index.tolist())

    return df.loc[train_idx].copy(), df.loc[test_idx].copy()


# --------------------------------------------------------------------------------------
# Permutation importance (ΔRMSE)
# --------------------------------------------------------------------------------------

def neg_rmse_scorer():
    def _neg_rmse(y_true, y_pred):
        return -rmse(y_true, y_pred)
    return make_scorer(_neg_rmse, greater_is_better=True)

def permutation_importance_delta_rmse(model, X: pd.DataFrame, y: np.ndarray, features: list[str], label: str) -> pd.DataFrame:
    if len(X) == 0:
        return pd.DataFrame(columns=["Model", "Season", "Feature", "MeanDeltaRMSE", "StdDeltaRMSE", "Rank"])

    pi = permutation_importance(
        model,
        X[features],
        y,
        scoring=neg_rmse_scorer(),
        n_repeats=PI_N_REPEATS,
        random_state=PI_RANDOM_STATE,
        n_jobs=-1,
    )

    imp = pd.DataFrame({
        "Model": label,
        "Feature": features,
        "MeanDeltaRMSE": pi.importances_mean,
        "StdDeltaRMSE": pi.importances_std,
    }).sort_values("MeanDeltaRMSE", ascending=False)

    imp["Rank"] = np.arange(1, len(imp) + 1)
    return imp


# --------------------------------------------------------------------------------------
# Experiment definitions
# --------------------------------------------------------------------------------------

GEO_BASE = ["Latitude", "Longitude", "Altitude", "NAO", "WeMO"]
GEO_MET  = ["Latitude", "Longitude", "Altitude", "NAO", "WeMO", "T", "pcp"]

EXPERIMENTS = [
    dict(exp_id="ANNUAL_CIRC",        features=GEO_BASE, seasonal=False, require_met=False),
    dict(exp_id="SEASONAL_CIRC",      features=GEO_BASE, seasonal=True,  require_met=False),
    dict(exp_id="ANNUAL_CIRC_MET",    features=GEO_MET,  seasonal=False, require_met=True),
    dict(exp_id="SEASONAL_CIRC_MET",  features=GEO_MET,  seasonal=True,  require_met=True),
]

def clean_gnip_for_experiment(gnip: pd.DataFrame, exp: dict, station_col: str) -> pd.DataFrame:
    req = exp["features"] + ["d18O", "Date", station_col]
    require_columns(gnip, req, context=f"GNIP ({exp['exp_id']})")
    return gnip.dropna(subset=req).copy()

def clean_moreno_for_experiment(moreno: pd.DataFrame, exp: dict, obs_col: str) -> pd.DataFrame:
    req = exp["features"] + [obs_col, "Date"]
    require_columns(moreno, req, context=f"Moreno ({exp['exp_id']})")
    return moreno.dropna(subset=req).copy()


# --------------------------------------------------------------------------------------
# Internal metrics: pooled test rows, global metrics
# --------------------------------------------------------------------------------------

def internal_metrics_stationtime_minimal(gnip: pd.DataFrame, exp: dict, station_col: str) -> dict:
    df = clean_gnip_for_experiment(gnip, exp, station_col)
    df = ensure_month_and_season(df)

    base_row = {
        "Experiment": exp["exp_id"],
        "Features": ",".join(exp["features"]),
        "SeasonalTrain": bool(exp["seasonal"]),
        "Require_T_PCP": bool(exp["require_met"]),
    }

    if len(df) == 0:
        return {**base_row, "N": 0, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "Spearman": np.nan,
                "N_train": 0, "N_test": 0, "N_stations": 0}

    n_stations_total = int(df[station_col].nunique())

    if not exp["seasonal"]:
        train_df, test_df = station_time_split(df, station_col, "Date", TEST_FRAC)
        if len(train_df) == 0 or len(test_df) == 0:
            return {**base_row, "N": 0, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "Spearman": np.nan,
                    "N_train": int(len(train_df)), "N_test": int(len(test_df)), "N_stations": n_stations_total}

        model = train_rf(train_df, exp["features"])
        y_true = test_df["d18O"].to_numpy(float)
        y_pred = model.predict(test_df[exp["features"]])
        met = compute_metrics(y_true, y_pred)

        return {**base_row,
                "N": met["N"], "RMSE": met["RMSE"], "MAE": met["MAE"], "R2": met["R2"], "Spearman": met["Spearman"],
                "N_train": int(len(train_df)), "N_test": int(len(test_df)), "N_stations": n_stations_total}

    y_all, p_all = [], []
    n_train_total, n_test_total = 0, 0

    for season in ["WET", "DRY"]:
        sub = df[df["Season"] == season].copy()
        if len(sub) == 0:
            continue

        train_df, test_df = station_time_split(sub, station_col, "Date", TEST_FRAC)
        if len(train_df) == 0 or len(test_df) == 0:
            continue

        model = train_rf(train_df, exp["features"])
        y_true = test_df["d18O"].to_numpy(float)
        y_pred = model.predict(test_df[exp["features"]])

        y_all.append(y_true)
        p_all.append(y_pred)
        n_train_total += int(len(train_df))
        n_test_total += int(len(test_df))

    if len(y_all) == 0:
        return {**base_row, "N": 0, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "Spearman": np.nan,
                "N_train": n_train_total, "N_test": n_test_total, "N_stations": n_stations_total}

    y_cat = np.concatenate(y_all)
    p_cat = np.concatenate(p_all)
    met = compute_metrics(y_cat, p_cat)

    return {**base_row,
            "N": met["N"], "RMSE": met["RMSE"], "MAE": met["MAE"], "R2": met["R2"], "Spearman": met["Spearman"],
            "N_train": n_train_total, "N_test": n_test_total, "N_stations": n_stations_total}


# --------------------------------------------------------------------------------------
# Fit final models on full GNIP (and save .pkl)
# --------------------------------------------------------------------------------------

def fit_models_on_full_gnip(gnip: pd.DataFrame, station_col: str) -> dict:
    fitted = {}
    for exp in EXPERIMENTS:
        exp_id = exp["exp_id"]
        df = clean_gnip_for_experiment(gnip, exp, station_col)
        df = ensure_month_and_season(df)
        if len(df) == 0:
            continue

        feats = exp["features"]
        if not exp["seasonal"]:
            model = train_rf(df, feats)
            fitted[exp_id] = {"features": feats, "seasonal": False, "model": model}
        else:
            df_w = df[df["Season"] == "WET"].copy()
            df_d = df[df["Season"] == "DRY"].copy()
            out = {"features": feats, "seasonal": True}
            if len(df_w):
                out["model_wet"] = train_rf(df_w, feats)
            if len(df_d):
                out["model_dry"] = train_rf(df_d, feats)
            fitted[exp_id] = out
    return fitted

def save_fitted_models(fitted: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for exp_id, obj in fitted.items():
        if not obj.get("seasonal", False):
            joblib.dump(obj["model"], out_dir / f"{exp_id}.pkl")
        else:
            if "model_wet" in obj:
                joblib.dump(obj["model_wet"], out_dir / f"{exp_id}_WET.pkl")
            if "model_dry" in obj:
                joblib.dump(obj["model_dry"], out_dir / f"{exp_id}_DRY.pkl")


# --------------------------------------------------------------------------------------
# External benchmark (Moreno)
# --------------------------------------------------------------------------------------

def external_metrics_for_subset(moreno: pd.DataFrame, exp: dict, subset: str, fitted_models: dict) -> dict:
    obs_col = choose_obs_col(moreno)
    df_test = clean_moreno_for_experiment(moreno, exp, obs_col)
    df_test = ensure_month_and_season(df_test)

    if subset == "WET_ONDJFM":
        df_test = df_test[df_test["Season"] == "WET"].copy()
    elif subset == "DRY_rest":
        df_test = df_test[df_test["Season"] == "DRY"].copy()

    if len(df_test) == 0:
        return {"Subset": subset, "Experiment": exp["exp_id"], "N": 0, "RMSE": np.nan, "R2": np.nan,
                "Bias": np.nan, "Spearman": np.nan, "MAE": np.nan}

    models = fitted_models.get(exp["exp_id"])
    if models is None:
        return {"Subset": subset, "Experiment": exp["exp_id"], "N": 0, "RMSE": np.nan, "R2": np.nan,
                "Bias": np.nan, "Spearman": np.nan, "MAE": np.nan}

    feats = models["features"]
    if not models.get("seasonal", False):
        y_pred = models["model"].predict(df_test[feats])
    else:
        y_pred = np.full(shape=(len(df_test),), fill_value=np.nan, dtype=float)
        wet_mask = (df_test["Season"] == "WET").to_numpy()
        dry_mask = (df_test["Season"] == "DRY").to_numpy()
        if wet_mask.any() and "model_wet" in models:
            y_pred[wet_mask] = models["model_wet"].predict(df_test.loc[wet_mask, feats])
        if dry_mask.any() and "model_dry" in models:
            y_pred[dry_mask] = models["model_dry"].predict(df_test.loc[dry_mask, feats])

    mask = np.isfinite(y_pred)
    y_true = df_test[obs_col].to_numpy(float)[mask]
    y_pred = y_pred[mask]

    met = compute_metrics(y_true, y_pred)
    return {
        "Subset": subset,
        "Experiment": exp["exp_id"],
        "N": met["N"],
        "RMSE": met["RMSE"],
        "R2": met["R2"],
        "Bias": met["Bias"],
        "Spearman": met["Spearman"],
        "MAE": met["MAE"],
    }

def baseline_metrics_external(moreno: pd.DataFrame, subset: str) -> list[dict]:
    obs_col = choose_obs_col(moreno)
    df = moreno.dropna(subset=[obs_col, "Date"]).copy()
    df = ensure_month_and_season(df)

    if subset == "WET_ONDJFM":
        df = df[df["Season"] == "WET"].copy()
    elif subset == "DRY_rest":
        df = df[df["Season"] == "DRY"].copy()

    out = []
    for b in ["d18O_DT", "d18O_GSM"]:
        if b not in df.columns:
            continue
        tmp = df.dropna(subset=[obs_col, b]).copy()
        if len(tmp) == 0:
            continue
        met = compute_metrics(tmp[obs_col].to_numpy(float), tmp[b].to_numpy(float))
        out.append({
            "Subset": subset,
            "Experiment": b,
            "N": met["N"],
            "RMSE": met["RMSE"],
            "R2": met["R2"],
            "Bias": met["Bias"],
            "Spearman": met["Spearman"],
            "MAE": met["MAE"],
        })
    return out

def add_skill(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["DeltaRMSE_vs_DT"] = np.nan
    df["DeltaRMSE_vs_GSM"] = np.nan
    df["Skill_vs_DT"] = np.nan
    df["Skill_vs_GSM"] = np.nan

    for subset in df["Subset"].unique():
        sub = df[df["Subset"] == subset]
        rmse_dt = sub.loc[sub["Experiment"] == "d18O_DT", "RMSE"]
        rmse_gsm = sub.loc[sub["Experiment"] == "d18O_GSM", "RMSE"]
        rmse_dt = float(rmse_dt.iloc[0]) if len(rmse_dt) else np.nan
        rmse_gsm = float(rmse_gsm.iloc[0]) if len(rmse_gsm) else np.nan

        m = df["Subset"] == subset
        df.loc[m, "DeltaRMSE_vs_DT"] = df.loc[m, "RMSE"] - rmse_dt
        df.loc[m, "DeltaRMSE_vs_GSM"] = df.loc[m, "RMSE"] - rmse_gsm

        df.loc[m, "Skill_vs_DT"] = 1.0 - (df.loc[m, "RMSE"] / rmse_dt) if np.isfinite(rmse_dt) and rmse_dt != 0 else np.nan
        df.loc[m, "Skill_vs_GSM"] = 1.0 - (df.loc[m, "RMSE"] / rmse_gsm) if np.isfinite(rmse_gsm) and rmse_gsm != 0 else np.nan

        df.loc[(df["Subset"] == subset) & (df["Experiment"] == "d18O_DT"), ["DeltaRMSE_vs_DT","Skill_vs_DT"]] = 0.0
        df.loc[(df["Subset"] == subset) & (df["Experiment"] == "d18O_GSM"), ["DeltaRMSE_vs_GSM","Skill_vs_GSM"]] = 0.0

    return df


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    check_inputs()

    try:
        gnip = pd.read_csv(GNIP_FILE)
    except Exception as e:
        raise RuntimeError(f"Could not read GNIP CSV: {GNIP_FILE}\n{e}") from e

    try:
        moreno = pd.read_csv(MORENO_FILE)
    except Exception as e:
        raise RuntimeError(f"Could not read Benchmark CSV: {MORENO_FILE}\n{e}") from e

    gnip = ensure_month_and_season(normalize_columns(gnip))
    moreno = ensure_month_and_season(normalize_columns(moreno))
    station_col = find_station_col(gnip)

    # ---------------- Internal ----------------
    internal_rows = []
    for exp in EXPERIMENTS:
        internal_rows.append(internal_metrics_stationtime_minimal(gnip, exp, station_col))

    df_internal = pd.DataFrame(internal_rows)
    df_internal.to_csv(OUT_BENCH_DIR / "training_summary_stationtime_models.csv", index=False)

    # ---------------- Fit final models (save .pkl) ----------------
    fitted = fit_models_on_full_gnip(gnip, station_col)
    save_fitted_models(fitted, OUT_MODEL_DIR)

    # ---------------- Feature importance (FULL GNIP; by season) ----------------
    imp_rows = []
    for exp in EXPERIMENTS:
        df = clean_gnip_for_experiment(gnip, exp, station_col)
        df = ensure_month_and_season(df)
        if len(df) == 0:
            continue

        feats = exp["features"]
        if not exp["seasonal"]:
            model = train_rf(df, feats)
            for season in ["WET", "DRY"]:
                part = df[df["Season"] == season].copy()
                if len(part) == 0:
                    continue
                imp = permutation_importance_delta_rmse(model, part, part["d18O"].to_numpy(float), feats, exp["exp_id"])
                imp.insert(1, "Season", season)
                imp_rows.append(imp)
        else:
            for season in ["WET", "DRY"]:
                part = df[df["Season"] == season].copy()
                if len(part) == 0:
                    continue
                model = train_rf(part, feats)
                imp = permutation_importance_delta_rmse(model, part, part["d18O"].to_numpy(float), feats, exp["exp_id"])
                imp.insert(1, "Season", season)
                imp_rows.append(imp)

    if len(imp_rows):
        feature_imp = pd.concat(imp_rows, ignore_index=True)
        feature_imp = feature_imp[["Model", "Season", "Feature", "MeanDeltaRMSE", "StdDeltaRMSE", "Rank"]]
        feature_imp.to_csv(OUT_BENCH_DIR / "feature_importance_GNIP.csv", index=False)
    else:
        pd.DataFrame(columns=["Model","Season","Feature","MeanDeltaRMSE","StdDeltaRMSE","Rank"]).to_csv(
            OUT_BENCH_DIR / "feature_importance_GNIP.csv", index=False
        )

    # ---------------- External (Moreno) ----------------
    subsets = ["ALL_months", "WET_ONDJFM", "DRY_rest"]
    out_rows = []
    for subset in subsets:
        for exp in EXPERIMENTS:
            out_rows.append(external_metrics_for_subset(moreno, exp, subset, fitted_models=fitted))
        out_rows.extend(baseline_metrics_external(moreno, subset))

    benchmark = pd.DataFrame(out_rows)
    benchmark = add_skill(benchmark)

    cols = [
        "Subset", "Experiment", "N",
        "RMSE", "R2", "Bias", "Skill_vs_DT", "Skill_vs_GSM",
        "Spearman", "MAE",
        "DeltaRMSE_vs_DT", "DeltaRMSE_vs_GSM",
    ]
    cols = [c for c in cols if c in benchmark.columns]
    benchmark = benchmark[cols]

    benchmark.to_csv(OUT_BENCH_DIR / "benchmark_Moreno_GLOBAL.csv", index=False)


if __name__ == "__main__":
    main()