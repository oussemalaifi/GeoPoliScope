"""
GeoPoliScope — Data Generation Module
======================================
Simulates realistic geopolitical indicators (1990–2025) for portfolio demo.
In production: replace with actual API calls to World Bank, Freedom House, V-Dem, UCDP.

Author: Oussama Laifi
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

# ── Country definitions ────────────────────────────────────────────────────────
COUNTRIES = {
    # (region, base_democracy, base_stability, base_gdp_pc, trajectory)
    "United States":      ("North America",  0.85, 0.80, 55000, "stable"),
    "Canada":             ("North America",  0.90, 0.92, 48000, "stable"),
    "Mexico":             ("North America",  0.55, 0.45, 10000, "improving"),
    "Brazil":             ("South America",  0.60, 0.40, 9000,  "volatile"),
    "Argentina":          ("South America",  0.65, 0.35, 11000, "volatile"),
    "Colombia":           ("South America",  0.55, 0.30, 7000,  "improving"),
    "Venezuela":          ("South America",  0.25, 0.10, 4000,  "declining"),
    "Chile":              ("South America",  0.80, 0.75, 15000, "stable"),
    "Peru":               ("South America",  0.52, 0.30, 7000,  "volatile"),
    "United Kingdom":     ("Western Europe", 0.92, 0.90, 42000, "stable"),
    "France":             ("Western Europe", 0.88, 0.85, 40000, "stable"),
    "Germany":            ("Western Europe", 0.93, 0.92, 46000, "stable"),
    "Sweden":             ("Western Europe", 0.96, 0.95, 52000, "stable"),
    "Norway":             ("Western Europe", 0.97, 0.96, 80000, "stable"),
    "Spain":              ("Western Europe", 0.82, 0.80, 30000, "stable"),
    "Italy":              ("Western Europe", 0.78, 0.72, 32000, "volatile"),
    "Poland":             ("Eastern Europe", 0.72, 0.70, 17000, "improving"),
    "Hungary":            ("Eastern Europe", 0.45, 0.55, 16000, "declining"),
    "Ukraine":            ("Eastern Europe", 0.52, 0.20, 4000,  "volatile"),
    "Russia":             ("Eastern Europe", 0.20, 0.30, 12000, "declining"),
    "Belarus":            ("Eastern Europe", 0.10, 0.25, 7000,  "declining"),
    "Turkey":             ("Middle East",    0.40, 0.40, 11000, "declining"),
    "Israel":             ("Middle East",    0.72, 0.50, 43000, "volatile"),
    "Saudi Arabia":       ("Middle East",    0.10, 0.55, 25000, "stable"),
    "Iran":               ("Middle East",    0.15, 0.30, 6000,  "declining"),
    "Iraq":               ("Middle East",    0.30, 0.10, 5000,  "volatile"),
    "Syria":              ("Middle East",    0.05, 0.02, 1500,  "declining"),
    "Yemen":              ("Middle East",    0.10, 0.01, 800,   "declining"),
    "United Arab Emirates":("Middle East",   0.20, 0.80, 45000, "stable"),
    "Egypt":              ("Africa",         0.20, 0.35, 4000,  "declining"),
    "Nigeria":            ("Africa",         0.38, 0.20, 2100,  "volatile"),
    "South Africa":       ("Africa",         0.68, 0.42, 6500,  "volatile"),
    "Ethiopia":           ("Africa",         0.28, 0.20, 900,   "volatile"),
    "Kenya":              ("Africa",         0.50, 0.40, 1800,  "improving"),
    "Ghana":              ("Africa",         0.68, 0.60, 2200,  "stable"),
    "Democratic Republic of Congo": ("Africa", 0.20, 0.05, 600, "declining"),
    "Mali":               ("Africa",         0.25, 0.10, 900,   "declining"),
    "Sudan":              ("Africa",         0.12, 0.05, 700,   "declining"),
    "Tanzania":           ("Africa",         0.45, 0.55, 1100,  "stable"),
    "Senegal":            ("Africa",         0.60, 0.58, 1600,  "stable"),
    "China":              ("Asia-Pacific",   0.10, 0.70, 13000, "improving"),
    "Japan":              ("Asia-Pacific",   0.88, 0.92, 40000, "stable"),
    "South Korea":        ("Asia-Pacific",   0.82, 0.85, 35000, "stable"),
    "India":              ("Asia-Pacific",   0.62, 0.55, 2500,  "improving"),
    "Indonesia":          ("Asia-Pacific",   0.60, 0.52, 4200,  "stable"),
    "Thailand":           ("Asia-Pacific",   0.40, 0.45, 7500,  "volatile"),
    "Myanmar":            ("Asia-Pacific",   0.20, 0.10, 1500,  "declining"),
    "Pakistan":           ("Asia-Pacific",   0.35, 0.20, 1600,  "volatile"),
    "Bangladesh":         ("Asia-Pacific",   0.42, 0.40, 2000,  "improving"),
    "North Korea":        ("Asia-Pacific",   0.01, 0.30, 600,   "declining"),
    "Australia":          ("Asia-Pacific",   0.93, 0.95, 55000, "stable"),
    "New Zealand":        ("Asia-Pacific",   0.95, 0.96, 44000, "stable"),
    "Afghanistan":        ("Asia-Pacific",   0.08, 0.02, 500,   "declining"),
}

TRAJECTORY_PARAMS = {
    "stable":    {"drift": 0.001, "noise": 0.02},
    "improving": {"drift": 0.008, "noise": 0.03},
    "declining": {"drift": -0.010, "noise": 0.03},
    "volatile":  {"drift": 0.000, "noise": 0.06},
}


def clamp(val, lo=0.01, hi=0.99):
    return max(lo, min(hi, val))


def generate_timeseries(base: float, years: list, traj: str, noise_scale: float = 1.0) -> list:
    """Random walk around a base value with trajectory drift."""
    p = TRAJECTORY_PARAMS[traj]
    vals, v = [], base
    for _ in years:
        v = clamp(v + p["drift"] + np.random.normal(0, p["noise"] * noise_scale))
        vals.append(round(v, 4))
    return vals


def build_dataset() -> pd.DataFrame:
    years = list(range(1990, 2026))
    records = []

    for country, (region, dem, stab, gdp_base, traj) in COUNTRIES.items():
        # Generate time series for each indicator
        dem_series  = generate_timeseries(dem, years, traj, 1.0)
        stab_series = generate_timeseries(stab, years, traj, 1.2)
        press_series = generate_timeseries(min(dem + 0.05, 0.99), years, traj, 0.9)
        corrupt_series = generate_timeseries(1 - stab * 0.8, years, traj, 1.1)

        # GDP with compound growth + shocks
        gdp_series = []
        gdp = gdp_base
        for i, y in enumerate(years):
            growth = {"stable": 0.025, "improving": 0.045, "declining": -0.01, "volatile": 0.015}[traj]
            shock = np.random.normal(0, 0.04)
            # Global crisis shocks
            if y in [1998, 2001, 2008, 2009, 2020]:
                shock -= np.random.uniform(0.03, 0.12)
            if y in [2010, 2021]:
                shock += np.random.uniform(0.02, 0.06)
            gdp = max(200, gdp * (1 + growth + shock))
            gdp_series.append(round(gdp, 1))

        # Conflict intensity (0-10 scale)
        conflict_base = (1 - stab) * 8
        conflict_series = []
        for i, y in enumerate(years):
            c = max(0, conflict_base + np.random.normal(0, 1.5))
            # Specific conflict escalations
            if country == "Syria" and y >= 2011:
                c = min(10, c + 5)
            if country == "Ukraine" and y >= 2014:
                c = min(10, c + 3)
            if country == "Ukraine" and y >= 2022:
                c = min(10, c + 2)
            if country == "Yemen" and y >= 2015:
                c = min(10, c + 4)
            conflict_series.append(round(c, 2))

        # Human development index
        hdi_base = 0.3 + dem * 0.3 + (gdp_base / 100000) * 0.4
        hdi_series = generate_timeseries(clamp(hdi_base, 0.2, 0.97), years, traj, 0.5)

        # Assemble rows
        for i, year in enumerate(years):
            records.append({
                "country":              country,
                "region":               region,
                "year":                 year,
                "democracy_index":      dem_series[i],
                "political_stability":  stab_series[i],
                "press_freedom":        press_series[i],
                "corruption_control":   1 - corrupt_series[i],
                "gdp_per_capita":       gdp_series[i],
                "hdi":                  hdi_series[i],
                "conflict_intensity":   conflict_series[i],
                "trajectory":           traj,
            })

    df = pd.DataFrame(records)
    df["freedom_category"] = pd.cut(
        df["democracy_index"],
        bins=[0, 0.35, 0.65, 1.0],
        labels=["Not Free", "Partly Free", "Free"]
    )
    df["gdp_log"] = np.log1p(df["gdp_per_capita"])
    df["stability_category"] = pd.cut(
        df["political_stability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Fragile", "Moderate", "Stable"]
    )
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(out / "geopolitical_indicators.csv", index=False)
    print(f"✅ Dataset saved → {out / 'geopolitical_indicators.csv'}")
    print(f"   Shape : {df.shape}")
    print(df.head(3).to_string())
