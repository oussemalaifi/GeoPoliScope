"""
GeoPoliScope — Exploratory Data Analysis & Correlations
=========================================================
Generates publication-quality visualisations:
  1. Global democracy heatmap (choropleth)
  2. Democracy evolution by region (line chart)
  3. GDP vs Democracy scatter (2023 snapshot)
  4. Conflict timeline by region
  5. Correlation matrix
  6. Fragility ranking (top 20)
  7. Democratic backsliding countries

All figures saved to outputs/figures/

Author: Oussama Laifi
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[2]
DATA    = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# ── Palette ────────────────────────────────────────────────────────────────────
PALETTE = {
    "North America":  "#4ECDC4",
    "South America":  "#45B7D1",
    "Western Europe": "#96CEB4",
    "Eastern Europe": "#FFEAA7",
    "Middle East":    "#DDA0DD",
    "Africa":         "#F7DC6F",
    "Asia-Pacific":   "#FF8C69",
}

BG   = "#0D1117"
GRID = "#21262D"
TEXT = "#E6EDF3"
ACC  = "#58A6FF"

LAYOUT = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(color=TEXT, family="IBM Plex Sans, sans-serif"),
    title_font=dict(size=18, color=TEXT),
    margin=dict(l=60, r=40, t=70, b=60),
)


def save(fig, name: str):
    path = FIGURES / f"{name}.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    print(f"  💾 {name}.html")


# ── Load ───────────────────────────────────────────────────────────────────────
def load():
    df   = pd.read_csv(DATA / "indicators_clean.csv")
    snap = pd.read_csv(DATA / "snapshot_2023.csv")
    return df, snap


# ── Fig 1 — Choropleth democracy heatmap ──────────────────────────────────────
def fig_choropleth(snap: pd.DataFrame):
    fig = px.choropleth(
        snap,
        locations="country",
        locationmode="country names",
        color="democracy_index",
        hover_name="country",
        hover_data={
            "democracy_index":    ":.2f",
            "political_stability":":.2f",
            "gdp_per_capita":     ":,.0f",
            "region":             True,
        },
        color_continuous_scale="RdYlGn",
        range_color=[0, 1],
        title="🌍 Democracy Index Worldwide — 2023 Snapshot",
    )
    fig.update_layout(
        **LAYOUT,
        coloraxis_colorbar=dict(
            title="Democracy<br>Index",
            tickvals=[0, 0.25, 0.50, 0.75, 1.0],
            ticktext=["Authoritarian", "Hybrid", "Partly Free", "Flawed Demo.", "Full Demo."],
            len=0.6,
        ),
        geo=dict(
            bgcolor=BG,
            lakecolor=BG,
            landcolor="#1C2128",
            coastlinecolor=GRID,
            showframe=False,
        ),
    )
    save(fig, "01_democracy_choropleth")


# ── Fig 2 — Regional democracy evolution ──────────────────────────────────────
def fig_regional_evolution(df: pd.DataFrame):
    reg = (df.groupby(["year", "region"])["democracy_index"]
             .mean()
             .reset_index())

    fig = px.line(
        reg, x="year", y="democracy_index", color="region",
        color_discrete_map=PALETTE,
        title="📈 Democracy Index Evolution by Region (1990–2025)",
        labels={"democracy_index": "Mean Democracy Index", "year": "Year", "region": "Region"},
        markers=False,
    )
    fig.update_traces(line_width=2.5)

    # Annotate key events
    events = {
        1991: "USSR Collapse",
        2001: "9/11",
        2008: "Global Financial Crisis",
        2011: "Arab Spring",
        2022: "Ukraine War",
    }
    for yr, label in events.items():
        fig.add_vline(
            x=yr, line_dash="dot", line_color="#8B949E", line_width=1,
            annotation_text=label,
            annotation_position="top right",
            annotation_font=dict(color="#8B949E", size=10),
        )

    fig.update_layout(
        **LAYOUT,
        xaxis=dict(gridcolor=GRID, showgrid=True),
        yaxis=dict(gridcolor=GRID, showgrid=True, range=[0, 1]),
        legend=dict(bgcolor="#161B22", bordercolor=GRID, borderwidth=1),
    )
    save(fig, "02_regional_democracy_evolution")


# ── Fig 3 — GDP vs Democracy scatter ──────────────────────────────────────────
def fig_gdp_democracy(snap: pd.DataFrame):
    fig = px.scatter(
        snap,
        x="gdp_per_capita",
        y="democracy_index",
        color="region",
        size="hdi",
        hover_name="country",
        hover_data={
            "gdp_per_capita":     ":,.0f",
            "democracy_index":    ":.2f",
            "political_stability":":.2f",
            "hdi":                ":.3f",
            "region":             False,
        },
        color_discrete_map=PALETTE,
        size_max=30,
        log_x=True,
        title="💰 GDP per Capita vs Democracy Index — 2023<br><sup>Bubble size = Human Development Index</sup>",
        labels={"gdp_per_capita": "GDP per Capita (USD, log scale)", "democracy_index": "Democracy Index"},
    )
    fig.update_layout(
        **LAYOUT,
        xaxis=dict(gridcolor=GRID, showgrid=True),
        yaxis=dict(gridcolor=GRID, showgrid=True, range=[0, 1]),
        legend=dict(bgcolor="#161B22", bordercolor=GRID, borderwidth=1),
    )

    # Add quadrant labels
    for text, x, y in [
        ("Wealthy<br>Democracies", 50000, 0.9),
        ("Wealthy<br>Autocracies", 40000, 0.15),
        ("Poor<br>Democracies",    700,   0.85),
        ("Poor<br>Autocracies",    600,   0.08),
    ]:
        fig.add_annotation(
            x=np.log10(x), y=y, text=text,
            showarrow=False,
            font=dict(color="#8B949E", size=10),
            xref="x", yref="y",
        )

    save(fig, "03_gdp_vs_democracy")


# ── Fig 4 — Conflict timeline ─────────────────────────────────────────────────
def fig_conflict_timeline(df: pd.DataFrame):
    reg = (df.groupby(["year", "region"])["conflict_intensity"]
             .mean()
             .reset_index())

    fig = px.area(
        reg, x="year", y="conflict_intensity", color="region",
        color_discrete_map=PALETTE,
        title="⚔️ Mean Conflict Intensity by Region (1990–2025)",
        labels={"conflict_intensity": "Conflict Intensity (0–10)", "year": "Year"},
    )
    fig.update_layout(
        **LAYOUT,
        xaxis=dict(gridcolor=GRID),
        yaxis=dict(gridcolor=GRID, range=[0, 5]),
        legend=dict(bgcolor="#161B22", bordercolor=GRID, borderwidth=1),
    )
    save(fig, "04_conflict_timeline")


# ── Fig 5 — Correlation matrix ────────────────────────────────────────────────
def fig_correlation(snap: pd.DataFrame):
    cols = {
        "democracy_index":      "Democracy",
        "political_stability":  "Stability",
        "press_freedom":        "Press Freedom",
        "corruption_control":   "Anti-Corruption",
        "gdp_per_capita":       "GDP/capita",
        "hdi":                  "HDI",
        "conflict_intensity":   "Conflict",
        "governance_score":     "Governance",
        "fragility_index":      "Fragility",
    }
    sub = snap[list(cols.keys())].rename(columns=cols)
    corr = sub.corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=11),
        hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(title="Pearson r"),
    ))
    fig.update_layout(
        **LAYOUT,
        title="🔗 Correlation Matrix — Geopolitical & Economic Indicators",
        xaxis=dict(side="bottom"),
        height=560,
    )
    save(fig, "05_correlation_matrix")


# ── Fig 6 — Top fragile states ────────────────────────────────────────────────
def fig_fragility_ranking(snap: pd.DataFrame):
    top = snap.nlargest(20, "fragility_index")[["country", "region", "fragility_index",
                                                "political_stability", "conflict_intensity"]]
    fig = px.bar(
        top.sort_values("fragility_index"),
        x="fragility_index",
        y="country",
        color="region",
        orientation="h",
        color_discrete_map=PALETTE,
        hover_data={"political_stability": ":.2f", "conflict_intensity": ":.1f"},
        title="🚨 Top 20 Most Fragile States — 2023",
        labels={"fragility_index": "Fragility Index (0–1)", "country": ""},
    )
    fig.update_layout(
        **LAYOUT,
        xaxis=dict(gridcolor=GRID),
        yaxis=dict(gridcolor=GRID),
        showlegend=True,
        legend=dict(bgcolor="#161B22"),
        height=600,
    )
    save(fig, "06_fragility_ranking")


# ── Fig 7 — Democratic backsliding ───────────────────────────────────────────
def fig_backsliding(df: pd.DataFrame):
    recent = df[df["year"] >= 2010]
    backsliders = (recent.groupby("country")["dem_5yr_change"]
                         .mean()
                         .sort_values()
                         .head(20)
                         .reset_index())
    backsliders.columns = ["country", "avg_5yr_dem_change"]
    backsliders = backsliders.merge(
        df[["country", "region"]].drop_duplicates(), on="country"
    )

    fig = px.bar(
        backsliders,
        x="avg_5yr_dem_change",
        y="country",
        color="region",
        orientation="h",
        color_discrete_map=PALETTE,
        title="📉 Strongest Democratic Backsliders (2010–2025)<br><sup>Average 5-year change in democracy index</sup>",
        labels={"avg_5yr_dem_change": "Avg 5-yr Democracy Change", "country": ""},
    )
    fig.add_vline(x=0, line_color=TEXT, line_width=1)
    fig.update_layout(
        **LAYOUT,
        xaxis=dict(gridcolor=GRID),
        height=580,
        legend=dict(bgcolor="#161B22"),
    )
    save(fig, "07_democratic_backsliding")


# ── Fig 8 — HDI Heatmap over time (top 30 countries) ─────────────────────────
def fig_hdi_heatmap(df: pd.DataFrame):
    pivot = (df[df["year"].isin(range(1990, 2026, 5))]
               .groupby(["country", "year"])["governance_score"]
               .mean()
               .unstack("year"))
    pivot = pivot.fillna(0)
    # Sort by 2023 value
    pivot = pivot.sort_values(2020, ascending=False).head(30)

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[str(y) for y in pivot.columns],
        y=pivot.index.tolist(),
        colorscale="RdYlGn",
        zmid=0.5,
        hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(title="Governance<br>Score"),
    ))
    fig.update_layout(
        **LAYOUT,
        title="🗺️ Governance Score Heatmap — Top 30 Countries (5-yr intervals)",
        xaxis_title="Year",
        height=750,
    )
    save(fig, "08_governance_heatmap")


# ── Main ───────────────────────────────────────────────────────────────────────
def run():
    print("🔍 Running EDA…")
    df, snap = load()

    fig_choropleth(snap)
    fig_regional_evolution(df)
    fig_gdp_democracy(snap)
    fig_conflict_timeline(df)
    fig_correlation(snap)
    fig_fragility_ranking(snap)
    fig_backsliding(df)
    fig_hdi_heatmap(df)

    print(f"\n✅ 8 figures saved → {FIGURES}")


if __name__ == "__main__":
    run()
