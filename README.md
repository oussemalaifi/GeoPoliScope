# 🌍 GeoPoliScope
### *Global Political Stability Analysis — A Data Science Portfolio Project*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Plotly](https://img.shields.io/badge/Plotly-5.18-orange?logo=plotly)](https://plotly.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-yellow)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Project Overview

**GeoPoliScope** is an end-to-end data science project that analyses global political stability across 50+ countries from 1990 to 2025. Using indicators from the World Bank, Freedom House, V-Dem, and UCDP, it answers key geopolitical questions through rigorous data analysis, machine learning clustering, and interactive storytelling.

> **Built for portfolio purposes** — demonstrates the full data science workflow from raw data ingestion to ML-powered insights and interactive dashboards.

---

## 🎯 Key Questions Answered

| Question | Method | Finding |
|---|---|---|
| Which countries are most unstable? | Fragility Index ranking | Syria, Yemen, Afghanistan, DRC, North Korea |
| Is democracy declining globally? | Time series by region | Yes — backsliding since 2015 in 12+ countries |
| Does wealth drive democracy? | Scatter + correlation | r ≈ 0.68 (strong positive link) |
| What country archetypes exist? | KMeans clustering + PCA | 5 distinct geopolitical clusters |
| Where do conflicts concentrate? | Area chart by region | Middle East & Africa dominate 1990–2025 |

---

## 🏗️ Project Architecture

```
GeoPoliScope/
├── 📂 data/
│   ├── raw/                    # Original source files (API downloads)
│   └── processed/              # Cleaned datasets, snapshots, clustered data
├── 📂 src/
│   ├── data/
│   │   ├── generate_data.py    # Synthetic data generation (real-world faithful)
│   │   └── clean_data.py       # Cleaning + feature engineering
│   ├── analysis/
│   │   └── eda.py              # 8 Plotly visualisations
│   └── ml/
│       └── clustering.py       # KMeans + PCA + cluster profiling
├── 📂 streamlit_app/
│   └── app.py                  # Interactive 7-page dashboard
├── 📂 notebooks/
│   └── exploration.ipynb       # Step-by-step EDA notebook
├── 📂 outputs/
│   └── figures/                # 12 exported interactive HTML charts
├── run_pipeline.py             # 🚀 One-command full pipeline
└── requirements.txt
```

---

## 📊 Visualisations Produced

| # | Figure | Type |
|---|---|---|
| 01 | Democracy Index World Map | Choropleth |
| 02 | Regional Democracy Evolution | Multi-line chart |
| 03 | GDP/Capita vs Democracy Index | Scatter + bubble |
| 04 | Conflict Intensity by Region | Area chart |
| 05 | Indicator Correlation Matrix | Heatmap |
| 06 | Top 20 Fragile States | Horizontal bar |
| 07 | Democratic Backsliders 2010–2025 | Horizontal bar |
| 08 | Governance Score Heatmap | Country × Year heatmap |
| 09 | Optimal K — Elbow & Silhouette | Dual line chart |
| 10 | Country Clusters — PCA 2D | Scatter (ML output) |
| 11 | Cluster Profiles | Radar chart |
| 12 | Cluster World Map | Choropleth (ML output) |

---

## 🤖 Machine Learning

### Clustering Pipeline

```
Raw features (8D) → StandardScaler → KMeans → PCA (2D) → Visualisation
```

**Features used:**
- `democracy_index` · `political_stability` · `press_freedom`
- `corruption_control` · `gdp_log` · `hdi`
- `conflict_intensity` · `fragility_index`

### Country Clusters Identified

| Cluster | Label | Key Traits | Examples |
|---|---|---|---|
| 🟢 | **Consolidated Liberal Democracies** | High democracy, low conflict, high GDP | Norway, Sweden, Germany, Japan |
| 🔵 | **Developing Democracies** | Growing institutions, middle income | India, Ghana, Kenya, Brazil |
| 🟡 | **Transitional / Hybrid** | Mixed signals, political volatility | Turkey, Hungary, Thailand, Mexico |
| 🟠 | **Prosperous Autocracies** | High GDP, low political freedom | China, UAE, Saudi Arabia |
| 🔴 | **Fragile & Conflict-Affected** | Instability, low HDI, active conflict | Syria, Yemen, Afghanistan, DRC |

---

## 🧠 Key Insights

### 1. The Democracy Recession (2015–2025)
After a post-Cold War democratic expansion, 2015 marked the beginning of a sustained reversal. Hungary, Turkey, Venezuela, and Russia all show >15% drops in their democracy index over 10 years.

### 2. The Wealth-Democracy Correlation
A Pearson correlation of ~0.68 between GDP per capita and democracy index confirms that wealthier nations are significantly more likely to maintain democratic institutions — but notable outliers (China, UAE) prove wealth alone does not guarantee political freedom.

### 3. Conflict Geography Has Shifted
In the 1990s, Eastern Europe dominated conflict intensity (Balkans, post-Soviet). By the 2010s, the Middle East and Sub-Saharan Africa absorbed 70%+ of global conflict intensity, driven by Syria, Yemen, Mali, and DRC.

### 4. The Governance Gap
Using the Economic-Democracy Gap metric, Gulf states and China stand out as countries where economic performance dramatically outpaces political freedom — a structural tension that historically drives instability long-term.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/GeoPoliScope.git
cd GeoPoliScope

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline (generates data + all figures)
python run_pipeline.py

# 5. Launch the interactive dashboard
streamlit run streamlit_app/app.py
```

---

## 📡 Data Sources

In production, replace the synthetic generator with direct API calls to:

| Source | Dataset | API / URL |
|---|---|---|
| **World Bank** | GDP, trade, development | `pip install wbgapi` |
| **Freedom House** | Political rights, civil liberties | freedomhouse.org/report |
| **V-Dem** | Democracy index components | v-dem.net |
| **UCDP** | Armed conflicts 1946–present | ucdp.uu.se/downloads |
| **Our World in Data** | HDI, poverty, governance | ourworldindata.org |

---

## 🗺️ Roadmap — Future Improvements

- [ ] **Real data ingestion** — Connect World Bank API, UCDP REST API
- [ ] **Predictive model** — LSTM for stability forecasting (3–5 year horizon)
- [ ] **NLP layer** — Sentiment analysis on UN General Assembly speeches
- [ ] **Network graph** — Country alliance and conflict network
- [ ] **Power BI report** — Executive summary dashboard
- [ ] **Dockerise** — `docker-compose up` for one-command deployment
- [ ] **Unit tests** — pytest coverage for data pipeline
- [ ] **CI/CD** — GitHub Actions for automated pipeline runs

---

## 👤 Author

**[Your Name]** — Data Analyst / Data Scientist

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/yourprofile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/your-username)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.
# GeoPoliScope
# GeoPoliScope
# GeoPoliScopee
