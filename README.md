# GeoPoliScope

Pipeline data complet, de la génération des données au tableau de bord Streamlit, autour de la stabilité politique de 53 pays entre 1990 et 2025.

![Projection PCA des 53 pays en deux groupes](docs/clusters.png)

> **Les données sont simulées.** `generate_data.py` produit des séries plausibles à partir de paramètres fixés à la main. Le projet démontre une chaîne de traitement ; ses chiffres ne disent rien de la situation réelle d'un pays.

## Ce que fait le pipeline

1. **Génération** : 1 908 lignes (53 pays × 36 ans), indicateurs de démocratie, stabilité, PIB, IDH et conflits
2. **Nettoyage et variables dérivées** : score de gouvernance, indice de fragilité, évolutions sur 5 ans
3. **Exploration** : 8 figures Plotly interactives
4. **Clustering** : standardisation, choix de K par silhouette, KMeans, projection PCA
5. **Restitution** : tableau de bord Streamlit

## Résultat du clustering

Le score de silhouette retient **K = 2** (0,417). Les deux premiers axes de la PCA portent 85 % de la variance.

| Groupe | Pays | Démocratie moy. | Stabilité moy. | Conflit moy. (sur 10) |
|---|---|---|---|---|
| Stable | 28 | 0,71 | 0,75 | 1,9 |
| Fragile | 25 | 0,17 | 0,20 | 6,7 |

KMeans numérote ses groupes au hasard. Les noms sont donc attribués après coup, selon le niveau moyen de gouvernance de chaque groupe.

## Lancer le projet

```bash
git clone https://github.com/oussemalaifi/GeoPoliScope.git
cd GeoPoliScope
pip install -r requirements.txt
python run_pipeline.py                  # données et 12 figures
streamlit run streamlit_app/app.py      # tableau de bord
```

## Organisation

```
src/data/           génération et nettoyage
src/analysis/       figures exploratoires
src/ml/             clustering
streamlit_app/      tableau de bord
outputs/figures/    12 figures HTML interactives
```

## Prochaine étape

Remplacer le générateur par des sources réelles : Banque mondiale, V-Dem, UCDP.

**Stack** : Python, pandas, scikit-learn, Plotly, Streamlit
