"""
GeoPoliScope — Data Cleaning & Feature Engineering
====================================================
Loads raw indicators, cleans, enriches with derived features,
and exports a model-ready dataset.

Author: Oussama Laifi
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW  = ROOT / "data" / "processed" / "geopolitical_indicators.csv"
OUT  = ROOT / "data" / "processed"


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} cols")
    return df


# ── 2. Clean ───────────────────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Drop full-duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"  Duplicates removed : {before - len(df)}")

    # Clip numeric bounds
    pct_cols = ["democracy_index", "political_stability", "press_freedom",
                "corruption_control", "hdi"]
    for c in pct_cols:
        df[c] = df[c].clip(0, 1)

    df["gdp_per_capita"]    = df["gdp_per_capita"].clip(lower=100)
    df["conflict_intensity"] = df["conflict_intensity"].clip(0, 10)

    # Missing values (none expected in synthetic data, but defensive)
    n_miss = df.isnull().sum().sum()
    if n_miss:
        print(f"  Missing cells filled : {n_miss}")
        df[pct_cols] = df[pct_cols].fillna(df[pct_cols].median())
        df["gdp_per_capita"] = df["gdp_per_capita"].fillna(
            df.groupby("country")["gdp_per_capita"].transform("median")
        )

    return df


# ── 3. Feature Engineering ─────────────────────────────────────────────────────
def engineer(df: pd.DataFrame) -> pd.DataFrame:

    # Composite Governance Score (weighted average)
    df["governance_score"] = (
        0.35 * df["democracy_index"] +
        0.25 * df["political_stability"] +
        0.20 * df["corruption_control"] +
        0.20 * df["press_freedom"]
    ).round(4)

    # Fragility Index (higher = more fragile)
    df["fragility_index"] = (
        (1 - df["political_stability"]) * 0.4 +
        (1 - df["democracy_index"])     * 0.3 +
        (df["conflict_intensity"] / 10) * 0.3
    ).round(4)

    # Economic-Democracy Gap (positive → richer than expected given democracy)
    gdp_rank = df.groupby("year")["gdp_per_capita"].rank(pct=True)
    dem_rank  = df.groupby("year")["democracy_index"].rank(pct=True)
    df["econ_dem_gap"] = (gdp_rank - dem_rank).round(4)

    # Year-over-year changes (per country)
    df = df.sort_values(["country", "year"])
    for col in ["democracy_index", "political_stability", "gdp_per_capita",
                "governance_score"]:
        df[f"{col}_yoy"] = df.groupby("country")[col].diff().round(4)

    # Rolling 5-year average stability
    df["stability_5yr_avg"] = (
        df.groupby("country")["political_stability"]
          .transform(lambda s: s.rolling(5, min_periods=1).mean())
          .round(4)
    )

    # Democratic Backsliding Flag
    # Country is backsliding if democracy dropped > 0.15 over 5 years
    df["dem_5yr_change"] = (
        df.groupby("country")["democracy_index"]
          .transform(lambda s: s - s.shift(5))
          .round(4)
    )
    df["backsliding"] = df["dem_5yr_change"] < -0.08

    # Era labels
    df["era"] = pd.cut(
        df["year"],
        bins=[1989, 1999, 2009, 2019, 2025],
        labels=["Post-Cold War (90s)", "Early 2000s", "2010s Decade", "2020s"]
    )

    return df


# ── 4. Snapshot for ML ─────────────────────────────────────────────────────────
def build_snapshot(df: pd.DataFrame, year: int = 2023) -> pd.DataFrame:
    """Latest available snapshot — used for clustering & ML."""
    snap = df[df["year"] == year].copy()
    snap = snap.dropna(subset=["governance_score", "gdp_per_capita"])
    snap = snap.reset_index(drop=True)
    return snap


# ── 5. Main ────────────────────────────────────────────────────────────────────
def run():
    df   = load_raw()
    df   = clean(df)
    df   = engineer(df)
    snap = build_snapshot(df)

    df.to_csv(OUT / "indicators_clean.csv",   index=False)
    snap.to_csv(OUT / "snapshot_2023.csv",    index=False)

    print(f"\n✅ indicators_clean.csv  → {df.shape}")
    print(f"✅ snapshot_2023.csv     → {snap.shape}")
    print("\nFeatures engineered:")
    new_cols = ["governance_score", "fragility_index", "econ_dem_gap",
                "stability_5yr_avg", "dem_5yr_change", "backsliding", "era"]
    for c in new_cols:
        print(f"  · {c}")


if __name__ == "__main__":
    run()
