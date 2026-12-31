"""
GeoPoliScope — Machine Learning: Country Clustering
=====================================================
Segments countries into meaningful geopolitical clusters using:
  - KMeans (with optimal k via Elbow + Silhouette)
  - PCA for dimensionality reduction & visualisation
  - UMAP for non-linear embedding (optional)
  - Cluster profiling & interpretation

Outputs:
  - outputs/figures/09_elbow_silhouette.html
  - outputs/figures/10_cluster_pca.html
  - outputs/figures/11_cluster_radar.html
  - outputs/figures/12_cluster_worldmap.html
  - data/processed/snapshot_clustered.csv

Author: Oussama Laifi
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[2]
DATA    = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

BG   = "#0D1117"
GRID = "#21262D"
TEXT = "#E6EDF3"

LAYOUT = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(color=TEXT, family="IBM Plex Sans, sans-serif"),
    title_font=dict(size=18, color=TEXT),
    margin=dict(l=60, r=40, t=70, b=60),
)

# KMeans numbers its clusters arbitrarily, so names are never tied to a cluster id.
# Clusters are ranked by governance (see name_clusters) and named from that ranking,
# from most fragile to most stable.
TIERS = {
    2: ["Fragile", "Stable"],
    3: ["Fragile", "Intermediate", "Stable"],
    4: ["Fragile", "Lower intermediate", "Upper intermediate", "Stable"],
    5: ["Fragile", "Lower intermediate", "Intermediate", "Upper intermediate", "Stable"],
}
LABEL_COLORS = {
    "Fragile":            "#FF6B6B",
    "Lower intermediate": "#FFB86B",
    "Intermediate":       "#FFEAA7",
    "Upper intermediate": "#45B7D1",
    "Stable":             "#4ECDC4",
}


def name_clusters(snap: pd.DataFrame) -> dict:
    """Map each cluster id to a tier name, ranked on its mean governance level."""
    cols = ["democracy_index", "political_stability", "corruption_control"]
    order = snap.groupby("cluster_id")[cols].mean().mean(axis=1).sort_values().index
    return dict(zip(order, TIERS[len(order)]))


# ── Feature selection ─────────────────────────────────────────────────────────
FEATURES = [
    "democracy_index",
    "political_stability",
    "press_freedom",
    "corruption_control",
    "gdp_log",
    "hdi",
    "conflict_intensity",
    "fragility_index",
]


def load():
    snap = pd.read_csv(DATA / "snapshot_2023.csv")
    snap["gdp_log"] = np.log1p(snap["gdp_per_capita"])
    return snap


def scale(snap: pd.DataFrame):
    X = snap[FEATURES].fillna(snap[FEATURES].median())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs, scaler


# ── Optimal K ─────────────────────────────────────────────────────────────────
def find_optimal_k(Xs: np.ndarray, k_range=range(2, 11)):
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(Xs, labels))
    return list(k_range), inertias, silhouettes


def fig_elbow_silhouette(ks, inertias, silhouettes):
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Elbow Method (Inertia)", "Silhouette Score"),
    )
    fig.add_trace(go.Scatter(
        x=ks, y=inertias,
        mode="lines+markers",
        line=dict(color="#58A6FF", width=2.5),
        marker=dict(size=8, color="#58A6FF"),
        name="Inertia",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ks, y=silhouettes,
        mode="lines+markers",
        line=dict(color="#4ECDC4", width=2.5),
        marker=dict(size=8, color="#4ECDC4"),
        name="Silhouette",
    ), row=1, col=2)
    # Highlight chosen K
    chosen_k = ks[np.argmax(silhouettes)]
    fig.add_vline(x=chosen_k, line_dash="dot", line_color="#FF6B6B", row=1, col=1)
    fig.add_vline(x=chosen_k, line_dash="dot", line_color="#FF6B6B",
                  annotation_text=f"Optimal K={chosen_k}",
                  annotation_position="top right",
                  annotation_font=dict(color="#FF6B6B"), row=1, col=2)
    fig.update_layout(
        **LAYOUT,
        title="🔍 Optimal Number of Clusters — Elbow & Silhouette Analysis",
        showlegend=False,
        xaxis=dict(title="Number of Clusters K", gridcolor=GRID),
        xaxis2=dict(title="Number of Clusters K", gridcolor=GRID),
        yaxis=dict(title="Inertia", gridcolor=GRID),
        yaxis2=dict(title="Silhouette Score", gridcolor=GRID),
    )
    path = FIGURES / "09_elbow_silhouette.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    print(f"  💾 09_elbow_silhouette.html  (optimal K={chosen_k})")
    return chosen_k


# ── KMeans ────────────────────────────────────────────────────────────────────
def run_kmeans(Xs: np.ndarray, k: int, snap: pd.DataFrame):
    km = KMeans(n_clusters=k, random_state=42, n_init=15)
    snap = snap.copy()
    snap["cluster_id"] = km.fit_predict(Xs)
    snap["cluster_label"] = snap["cluster_id"].map(name_clusters(snap))
    snap["cluster_color"] = snap["cluster_label"].map(LABEL_COLORS)
    sil = silhouette_score(Xs, snap["cluster_id"])
    print(f"  KMeans k={k}  Silhouette={sil:.3f}")
    return snap, km


# ── PCA visualisation ─────────────────────────────────────────────────────────
def fig_pca(Xs: np.ndarray, snap: pd.DataFrame):
    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(Xs)
    var = pca.explained_variance_ratio_
    snap = snap.copy()
    snap["PC1"], snap["PC2"], snap["PC3"] = coords[:, 0], coords[:, 1], coords[:, 2]

    fig = px.scatter(
        snap,
        x="PC1", y="PC2",
        color="cluster_label",
        hover_name="country",
        hover_data={
            "democracy_index":    ":.2f",
            "gdp_per_capita":     ":,.0f",
            "political_stability":":.2f",
            "cluster_label":      False,
            "PC1": False, "PC2": False,
        },
        color_discrete_map=LABEL_COLORS,
        size_max=14,
        symbol="cluster_label",
        title=(f"🗂️ Country Clusters — PCA Projection<br>"
               f"<sup>PC1 explains {var[0]:.1%}, PC2 explains {var[1]:.1%} of variance</sup>"),
        labels={"PC1": f"PC1 ({var[0]:.1%})", "PC2": f"PC2 ({var[1]:.1%})"},
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color="#0D1117")))
    fig.update_layout(
        **LAYOUT,
        xaxis=dict(gridcolor=GRID, zeroline=True, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zeroline=True, zerolinecolor=GRID),
        legend=dict(bgcolor="#161B22", bordercolor=GRID, title="Cluster"),
    )
    path = FIGURES / "10_cluster_pca.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    print("  💾 10_cluster_pca.html")
    return snap


# ── Radar chart — cluster profiles ────────────────────────────────────────────
def fig_radar(snap: pd.DataFrame):
    profile_cols = [
        "democracy_index", "political_stability", "press_freedom",
        "corruption_control", "hdi", "conflict_intensity",
    ]
    pretty = {
        "democracy_index":    "Democracy",
        "political_stability":"Stability",
        "press_freedom":      "Press Freedom",
        "corruption_control": "Anti-Corruption",
        "hdi":                "HDI",
        "conflict_intensity": "Conflict (inv.)",
    }
    profile = snap.groupby("cluster_label")[profile_cols].mean()
    # Invert conflict so higher = better
    profile["conflict_intensity"] = 1 - profile["conflict_intensity"] / 10

    fig = go.Figure()
    cats = [pretty[c] for c in profile_cols]

    for cid, row in profile.iterrows():
        vals = list(row.values)
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            name=cid,
            line=dict(color=LABEL_COLORS[cid], width=2),
            fillcolor=LABEL_COLORS[cid],
            opacity=0.25,
        ))

    fig.update_layout(
        **LAYOUT,
        polar=dict(
            bgcolor=BG,
            radialaxis=dict(range=[0, 1], gridcolor=GRID, tickcolor=TEXT),
            angularaxis=dict(gridcolor=GRID, tickcolor=TEXT),
        ),
        title="🕸️ Cluster Profiles — Radar Chart",
        legend=dict(bgcolor="#161B22", bordercolor=GRID),
        height=600,
    )
    path = FIGURES / "11_cluster_radar.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    print("  💾 11_cluster_radar.html")


# ── World map of clusters ─────────────────────────────────────────────────────
def fig_cluster_worldmap(snap: pd.DataFrame):
    fig = px.choropleth(
        snap,
        locations="country",
        locationmode="country names",
        color="cluster_label",
        hover_name="country",
        hover_data={
            "democracy_index":    ":.2f",
            "political_stability":":.2f",
            "gdp_per_capita":     ":,.0f",
            "cluster_label":      False,
        },
        color_discrete_map=LABEL_COLORS,
        title="🌐 Country Clusters — Global Distribution",
    )
    fig.update_layout(
        **LAYOUT,
        geo=dict(
            bgcolor=BG,
            lakecolor=BG,
            landcolor="#1C2128",
            coastlinecolor=GRID,
            showframe=False,
        ),
        legend=dict(bgcolor="#161B22", bordercolor=GRID, title="Cluster", x=0, y=0),
    )
    path = FIGURES / "12_cluster_worldmap.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    print("  💾 12_cluster_worldmap.html")


# ── Cluster stats table ───────────────────────────────────────────────────────
def print_cluster_summary(snap: pd.DataFrame):
    summary = snap.groupby("cluster_label").agg(
        n_countries=("country", "count"),
        avg_democracy=("democracy_index", "mean"),
        avg_stability=("political_stability", "mean"),
        avg_gdp=("gdp_per_capita", "mean"),
        avg_hdi=("hdi", "mean"),
        avg_conflict=("conflict_intensity", "mean"),
    ).round(3)
    print("\n📊 Cluster Summary:")
    print(summary.to_string())

    # List countries per cluster
    print("\n🗺️ Countries per cluster:")
    for cid, grp in snap.groupby("cluster_label"):
        countries = ", ".join(sorted(grp["country"].tolist()))
        print(f"\n  [{cid}]\n  {countries}")


# ── Main ───────────────────────────────────────────────────────────────────────
def run():
    print("🤖 Running ML clustering…")
    snap = load()
    Xs, _ = scale(snap)

    ks, inertias, silhouettes = find_optimal_k(Xs)
    chosen_k = fig_elbow_silhouette(ks, inertias, silhouettes)
    chosen_k = min(chosen_k, 5)  # cap at 5 for interpretability

    snap, km = run_kmeans(Xs, chosen_k, snap)
    snap     = fig_pca(Xs, snap)
    fig_radar(snap)
    fig_cluster_worldmap(snap)
    print_cluster_summary(snap)

    snap.to_csv(DATA / "snapshot_clustered.csv", index=False)
    print(f"\n✅ snapshot_clustered.csv saved → {DATA}")


if __name__ == "__main__":
    run()
