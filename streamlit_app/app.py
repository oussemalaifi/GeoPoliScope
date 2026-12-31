"""
GeoPoliScope — Interactive Streamlit Dashboard
===============================================
Launch:  streamlit run streamlit_app/app.py

Author: Oussama Laifi
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoPoliScope",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;600&display=swap');
  html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
  .main { background: #0D1117; }
  .metric-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
  }
  .metric-value { font-size: 2rem; font-weight: 600; color: #58A6FF; }
  .metric-label { font-size: 0.8rem; color: #8B949E; text-transform: uppercase; letter-spacing: 0.05em; }
  h1, h2, h3 { color: #E6EDF3 !important; }
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent

@st.cache_data
def load_data():
    df   = pd.read_csv(ROOT / "data/processed/indicators_clean.csv")
    snap = pd.read_csv(ROOT / "data/processed/snapshot_2023.csv")
    try:
        clust = pd.read_csv(ROOT / "data/processed/snapshot_clustered.csv")
    except FileNotFoundError:
        clust = snap.copy()
        clust["cluster_label"] = "Run pipeline first"
    return df, snap, clust

df, snap, clust = load_data()

PALETTE = {
    "North America":  "#4ECDC4",
    "South America":  "#45B7D1",
    "Western Europe": "#96CEB4",
    "Eastern Europe": "#FFEAA7",
    "Middle East":    "#DDA0DD",
    "Africa":         "#F7DC6F",
    "Asia-Pacific":   "#FF8C69",
}

BG = "#0D1117"

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/ios/100/58A6FF/globe--v1.png", width=60)
st.sidebar.title("GeoPoliScope")
st.sidebar.caption("Global Political Analysis · 1990–2025")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "🗺️ World Map", "📈 Time Series", "💰 GDP × Democracy",
     "🤖 ML Clusters", "📊 Country Profile", "⚔️ Conflict Analysis"],
)

regions  = ["All"] + sorted(df["region"].unique().tolist())
sel_reg  = st.sidebar.multiselect("Filter by Region", regions[1:], default=regions[1:])
yr_range = st.sidebar.slider("Year Range", 1990, 2025, (1990, 2025))

df_f = df[df["year"].between(*yr_range)]
if sel_reg:
    df_f = df_f[df_f["region"].isin(sel_reg)]
    snap_f = snap[snap["region"].isin(sel_reg)]
    clust_f = clust[clust["region"].isin(sel_reg)]
else:
    snap_f, clust_f = snap, clust

st.sidebar.markdown("---")
st.sidebar.caption("Made with ♥ using Python · Plotly · Streamlit")

# ── PAGES ─────────────────────────────────────────────────────────────────────

# ── Overview ──────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.title("🌍 GeoPoliScope — Global Political Stability Analysis")
    st.markdown("*Tracking democracy, conflict, and governance across 50+ countries (1990–2025)*")
    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, f"{snap_f['country'].nunique()}", "Countries"),
        (c2, f"{df_f['year'].nunique()}", "Years"),
        (c3, f"{snap_f['democracy_index'].mean():.2f}", "Avg Democracy"),
        (c4, f"{snap_f['political_stability'].mean():.2f}", "Avg Stability"),
        (c5, f"{snap_f['conflict_intensity'].mean():.1f}/10", "Avg Conflict"),
    ]
    for col, val, lab in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-value">{val}</div>
              <div class="metric-label">{lab}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("### 📉 Key Insights")
    col1, col2 = st.columns(2)

    with col1:
        st.info("**Democracy Trends**: Global democracy peaked in the early 2000s and has faced backsliding since 2015, driven by Hungary, Turkey, and Venezuela.")
        st.warning("**Fragile States**: Syria, Yemen, Afghanistan, DRC, and Sudan consistently rank as the world's most fragile — with conflict intensity above 7/10.")

    with col2:
        st.success("**Economic Correlation**: Strong positive correlation (r ≈ 0.68) between GDP per capita and democracy index across all regions.")
        st.error("**Democratic Backsliding**: 12 of 50 analysed countries show sustained democratic regression since 2010.")

    # Mini regional overview chart
    reg_avg = df_f.groupby(["year", "region"])[["democracy_index", "political_stability"]].mean().reset_index()
    fig = px.line(
        reg_avg, x="year", y="democracy_index", color="region",
        color_discrete_map=PALETTE,
        title="Regional Democracy Index Over Time",
        template="plotly_dark",
    )
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=350)
    st.plotly_chart(fig, use_container_width=True)

# ── World Map ─────────────────────────────────────────────────────────────────
elif page == "🗺️ World Map":
    st.title("🗺️ World Map — 2023 Snapshot")
    indicator = st.selectbox("Select Indicator", [
        "democracy_index", "political_stability", "press_freedom",
        "corruption_control", "gdp_per_capita", "hdi",
        "conflict_intensity", "governance_score", "fragility_index",
    ])
    scale_log = st.checkbox("Log scale (useful for GDP)", value=(indicator == "gdp_per_capita"))
    col_scale  = "RdYlGn" if indicator not in ["conflict_intensity", "fragility_index"] else "RdYlGn_r"
    plot_col   = np.log1p(snap_f[indicator]) if scale_log else snap_f[indicator]
    snap_plot  = snap_f.copy()
    snap_plot["_plot"] = plot_col

    fig = px.choropleth(
        snap_plot,
        locations="country",
        locationmode="country names",
        color="_plot",
        hover_name="country",
        hover_data={"democracy_index":":.2f", "political_stability":":.2f", "gdp_per_capita":":,.0f"},
        color_continuous_scale=col_scale,
        title=f"World Map — {indicator.replace('_', ' ').title()} (2023)",
        template="plotly_dark",
    )
    fig.update_layout(paper_bgcolor=BG, geo=dict(bgcolor=BG, landcolor="#1C2128"), height=550)
    st.plotly_chart(fig, use_container_width=True)

# ── Time Series ───────────────────────────────────────────────────────────────
elif page == "📈 Time Series":
    st.title("📈 Temporal Evolution")
    indicator = st.selectbox("Indicator", [
        "democracy_index", "political_stability", "governance_score",
        "conflict_intensity", "fragility_index", "hdi",
    ])
    agg_by = st.radio("Aggregate by", ["Region", "Country"], horizontal=True)

    if agg_by == "Region":
        agg = df_f.groupby(["year", "region"])[indicator].mean().reset_index()
        fig = px.line(agg, x="year", y=indicator, color="region",
                      color_discrete_map=PALETTE, template="plotly_dark",
                      markers=False, title=f"{indicator} by Region")
    else:
        countries = st.multiselect("Select countries", sorted(df["country"].unique()), default=["France", "Russia", "China", "United States"])
        sub = df_f[df_f["country"].isin(countries)]
        fig = px.line(sub, x="year", y=indicator, color="country",
                      template="plotly_dark", markers=False,
                      title=f"{indicator} — selected countries")

    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=450)
    st.plotly_chart(fig, use_container_width=True)

# ── GDP × Democracy ───────────────────────────────────────────────────────────
elif page == "💰 GDP × Democracy":
    st.title("💰 GDP per Capita × Democracy Index")
    yr = st.slider("Select Year", 1990, 2025, 2023)
    sub = df[df["year"] == yr]
    if sel_reg:
        sub = sub[sub["region"].isin(sel_reg)]

    fig = px.scatter(
        sub, x="gdp_per_capita", y="democracy_index",
        color="region", size="hdi", hover_name="country",
        color_discrete_map=PALETTE, size_max=28,
        log_x=True, template="plotly_dark",
        title=f"GDP/capita vs Democracy — {yr}",
        labels={"gdp_per_capita": "GDP per Capita (log)", "democracy_index": "Democracy Index"},
    )
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=500)
    st.plotly_chart(fig, use_container_width=True)

    corr = sub[["gdp_per_capita", "democracy_index"]].corr().iloc[0, 1]
    st.metric("Pearson Correlation (GDP vs Democracy)", f"{corr:.3f}")

# ── ML Clusters ───────────────────────────────────────────────────────────────
elif page == "🤖 ML Clusters":
    st.title("🤖 Country Clustering — Machine Learning")
    if "cluster_label" not in clust_f.columns:
        st.error("Run the pipeline first: `python run_pipeline.py`")
    else:
        fig = px.scatter(
            clust_f, x="democracy_index", y="political_stability",
            color="cluster_label", size="gdp_per_capita",
            hover_name="country", template="plotly_dark",
            size_max=25, title="Country Clusters — Democracy vs Stability",
        )
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=500)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Cluster Summary")
        summary = (clust_f.groupby("cluster_label")
                          .agg(countries=("country","count"),
                               avg_democracy=("democracy_index","mean"),
                               avg_stability=("political_stability","mean"),
                               avg_gdp=("gdp_per_capita","mean"))
                          .round(3))
        st.dataframe(summary, use_container_width=True)

# ── Country Profile ───────────────────────────────────────────────────────────
elif page == "📊 Country Profile":
    st.title("📊 Country Deep Dive")
    country = st.selectbox("Select Country", sorted(df["country"].unique()))
    sub = df[df["country"] == country].sort_values("year")

    c1, c2, c3, c4 = st.columns(4)
    latest = sub[sub["year"] == sub["year"].max()].iloc[0]
    c1.metric("Democracy Index", f"{latest['democracy_index']:.2f}")
    c2.metric("Political Stability", f"{latest['political_stability']:.2f}")
    c3.metric("GDP per Capita", f"${latest['gdp_per_capita']:,.0f}")
    c4.metric("Conflict Intensity", f"{latest['conflict_intensity']:.1f}/10")

    indicators = ["democracy_index", "political_stability", "governance_score", "gdp_per_capita"]
    figs = []
    for ind in indicators:
        f = px.line(sub, x="year", y=ind, template="plotly_dark",
                    title=ind.replace("_", " ").title())
        f.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=200,
                        margin=dict(l=40, r=20, t=40, b=30))
        figs.append(f)

    col1, col2 = st.columns(2)
    for i, (col, fig) in enumerate(zip([col1, col2, col1, col2], figs)):
        col.plotly_chart(fig, use_container_width=True)

# ── Conflict Analysis ─────────────────────────────────────────────────────────
elif page == "⚔️ Conflict Analysis":
    st.title("⚔️ Conflict Intensity Analysis")
    reg_conf = df_f.groupby(["year", "region"])["conflict_intensity"].mean().reset_index()
    fig = px.area(
        reg_conf, x="year", y="conflict_intensity", color="region",
        color_discrete_map=PALETTE, template="plotly_dark",
        title="Mean Conflict Intensity by Region",
    )
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=400)
    st.plotly_chart(fig, use_container_width=True)

    top_conflict = snap_f.nlargest(10, "conflict_intensity")[
        ["country", "region", "conflict_intensity", "political_stability"]
    ]
    st.markdown("### 🔴 Most Conflict-Affected Countries (2023)")
    st.dataframe(top_conflict, use_container_width=True)
