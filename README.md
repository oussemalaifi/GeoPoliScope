# GeoPoliScope

An end-to-end data pipeline, from data generation to a Streamlit dashboard, on the political stability of 53 countries between 1990 and 2025.

![PCA projection of the 53 countries in two groups](docs/clusters.png)

> **The data is simulated.** `generate_data.py` produces plausible series from hand-set parameters. The project demonstrates a processing chain. Its figures say nothing about the real situation of any country.

## What the pipeline does

1. **Generate**: 1,908 rows (53 countries × 36 years) of democracy, stability, GDP, HDI and conflict indicators
2. **Clean and derive**: governance score, fragility index, five-year changes
3. **Explore**: 8 interactive Plotly figures
4. **Cluster**: scaling, choice of K by silhouette, KMeans, PCA projection
5. **Present**: a Streamlit dashboard

## Clustering result

The silhouette score selects **K = 2** (0.417). The first two PCA axes carry 85% of the variance.

| Group | Countries | Mean democracy | Mean stability | Mean conflict (out of 10) |
|---|---|---|---|---|
| Stable | 28 | 0.71 | 0.75 | 1.9 |
| Fragile | 25 | 0.17 | 0.20 | 6.7 |

KMeans numbers its groups arbitrarily, so the names are assigned afterwards, from each group's mean governance level.

## Run it

```bash
git clone https://github.com/oussemalaifi/GeoPoliScope.git
cd GeoPoliScope
pip install -r requirements.txt
python run_pipeline.py                  # data and 12 figures
streamlit run streamlit_app/app.py      # dashboard
```

## Layout

```
src/data/           generation and cleaning
src/analysis/       exploratory figures
src/ml/             clustering
streamlit_app/      dashboard
outputs/figures/    12 interactive HTML figures
```

## Next step

Replace the generator with real sources: World Bank, V-Dem, UCDP.

**Stack**: Python, pandas, scikit-learn, Plotly, Streamlit
