"""
GeoPoliScope — Main Pipeline
=============================
Run this file to execute the full project end-to-end:

  Step 1 → Generate synthetic dataset (real-world-faithful)
  Step 2 → Clean & feature-engineer
  Step 3 → Exploratory Data Analysis (8 figures)
  Step 4 → Machine Learning clustering (4 figures)

Usage:
  python run_pipeline.py

Author: Oussama Laifi
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data.generate_data import build_dataset
from data.clean_data     import clean, engineer, build_snapshot
from analysis.eda        import (
    load as eda_load,
    fig_choropleth, fig_regional_evolution, fig_gdp_democracy,
    fig_conflict_timeline, fig_correlation,
    fig_fragility_ranking, fig_backsliding, fig_hdi_heatmap,
)
from ml.clustering import (
    load as ml_load, scale, find_optimal_k,
    fig_elbow_silhouette, run_kmeans, fig_pca,
    fig_radar, fig_cluster_worldmap, print_cluster_summary,
)

from pathlib import Path
import pandas as pd

ROOT    = Path(__file__).parent
PROC    = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
PROC.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def divider(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def main():
    t0 = time.time()

    # ── Step 1: Data Generation ──────────────────────────────────────────────
    divider("STEP 1 — Data Generation")
    df_raw = build_dataset()
    df_raw.to_csv(PROC / "geopolitical_indicators.csv", index=False)
    print(f"  Raw dataset: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols")

    # ── Step 2: Cleaning & Feature Engineering ───────────────────────────────
    divider("STEP 2 — Cleaning & Feature Engineering")
    df   = clean(df_raw)
    df   = engineer(df)
    snap = build_snapshot(df, year=2023)
    df.to_csv(PROC / "indicators_clean.csv",  index=False)
    snap.to_csv(PROC / "snapshot_2023.csv",   index=False)
    print(f"  Clean dataset : {df.shape}")
    print(f"  2023 Snapshot : {snap.shape}")

    # ── Step 3: EDA ──────────────────────────────────────────────────────────
    divider("STEP 3 — Exploratory Data Analysis")
    df2, snap2 = eda_load()
    fig_choropleth(snap2)
    fig_regional_evolution(df2)
    fig_gdp_democracy(snap2)
    fig_conflict_timeline(df2)
    fig_correlation(snap2)
    fig_fragility_ranking(snap2)
    fig_backsliding(df2)
    fig_hdi_heatmap(df2)

    # ── Step 4: ML Clustering ────────────────────────────────────────────────
    divider("STEP 4 — Machine Learning: Clustering")
    import numpy as np
    snap3 = ml_load()
    Xs, _ = scale(snap3)
    ks, inertias, silhouettes = find_optimal_k(Xs)
    chosen_k = fig_elbow_silhouette(ks, inertias, silhouettes)
    chosen_k = min(chosen_k, 5)
    snap3, km = run_kmeans(Xs, chosen_k, snap3)
    snap3 = fig_pca(Xs, snap3)
    fig_radar(snap3)
    fig_cluster_worldmap(snap3)
    print_cluster_summary(snap3)
    snap3.to_csv(PROC / "snapshot_clustered.csv", index=False)

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    divider(f"✅ PIPELINE COMPLETE — {elapsed:.1f}s")
    print(f"  Data files  → {PROC}")
    print(f"  Figures     → {FIGURES} (12 interactive HTML files)")
    print("\n  Open any .html file in your browser to explore.")
    print("  To launch the Streamlit dashboard: streamlit run streamlit_app/app.py")


if __name__ == "__main__":
    main()
