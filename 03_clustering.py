"""
03_clustering.py  --  CLUSTERING (K-Means + hierarchical)
This script groups counties based on similar disaster patterns.
 It looks at disaster types, how often disasters occur, and typical 
 damage and FEMA funding. I used K-Means and hierarchical clustering
 to group the counties and compare how well the methods matched.
 I also looked at whether the clusters had anything in common 
 in terms of region and local economic factors.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from config import PROCESSED_DIR, TABLE_DIR, RANDOM_SEED, START_YEAR, END_YEAR, save_fig
from modeling_utils import load_master

N_YEARS = END_YEAR - START_YEAR + 1
MIN_RECORDS = 3          # ignore counties with almost no disaster history

master = load_master()

# 1. Build one row per county
# share of each county's disaster records that belong to each hazard group
share = (master.pivot_table(index="county_fips", columns="hazard_group",
                            values="year", aggfunc="count", fill_value=0))
n_records = share.sum(axis=1)
share = share.div(n_records, axis=0).add_prefix("share_")

county = share.copy()
county["records_per_year"] = n_records / N_YEARS
# average over records that actually had damage / funding
county["mean_log_damage"] = master[master["damage_total"] > 0].groupby("county_fips")["log_damage"].mean()
county["mean_log_funding"] = master[master["federal_funding"] > 0].groupby("county_fips")["log_funding"].mean()
county[["mean_log_damage", "mean_log_funding"]] = county[["mean_log_damage", "mean_log_funding"]].fillna(0)
county = county[n_records >= MIN_RECORDS]
print(f"Clustering {len(county):,} counties with {county.shape[1]} features")

X = StandardScaler().fit_transform(county)   # put all features on the same scale

# 2. Choose k for K-Means: elbow (inertia) + silhouette
ks = list(range(2, 11))
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(ks, inertia, "o-", color="#1F2A44"); axes[0].set_title("Elbow plot")
axes[0].set_xlabel("Number of clusters (k)"); axes[0].set_ylabel("Inertia (within-cluster SS)")
axes[1].plot(ks, sil, "o-", color="#0F8B8D"); axes[1].set_title("Silhouette score")
axes[1].set_xlabel("Number of clusters (k)"); axes[1].set_ylabel("Mean silhouette")
save_fig(fig, "cluster_choose_k")

# k=2 is usually a trivial split, so pick the best silhouette among k = 3..8
best_k = max(range(3, 9), key=lambda k: sil[ks.index(k)])
print(f"Chosen k = {best_k} (silhouette {sil[ks.index(best_k)]:.3f})")

# 3. Final K-Means and hierarchical (Ward) clusterings
county["kmeans_cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_SEED).fit_predict(X)
county["hier_cluster"] = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X)
ari = adjusted_rand_score(county["kmeans_cluster"], county["hier_cluster"])
print(f"Agreement between K-Means and hierarchical (adjusted Rand index): {ari:.3f}")

# dendrogram of the hierarchical clustering (only the top merges are drawn)
fig, ax = plt.subplots(figsize=(9, 4))
dendrogram(linkage(X, method="ward"), truncate_mode="lastp", p=30, ax=ax,
           no_labels=True, color_threshold=None)
ax.set_title("Hierarchical clustering (Ward) - top 30 merges")
ax.set_ylabel("Distance")
save_fig(fig, "cluster_dendrogram")

# 4. Visualise in 2-D with PCA
pca = PCA(n_components=2, random_state=RANDOM_SEED)
coords = pca.fit_transform(X)
fig, ax = plt.subplots(figsize=(7, 5.5))
scatter = ax.scatter(coords[:, 0], coords[:, 1], c=county["kmeans_cluster"], cmap="tab10", s=12, alpha=0.8)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
ax.set_title(f"Counties by disaster profile (K-Means, k={best_k})")
ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
save_fig(fig, "cluster_pca_scatter")

# 5. INTERPRET the clusters: what is typical in each, and where are they?
county = county.reset_index()
info = (master.drop_duplicates("county_fips")
              [["county_fips", "county_name", "region", "median_income", "median_home_value", "poverty_rate"]])
county = county.merge(info, on="county_fips", how="left")

profile = county.groupby("kmeans_cluster").agg(
    counties=("county_fips", "count"),
    records_per_year=("records_per_year", "mean"),
    mean_log_damage=("mean_log_damage", "mean"),
    mean_log_funding=("mean_log_funding", "mean"),
    median_income=("median_income", "median"),
    median_home_value=("median_home_value", "median"),
    poverty_rate=("poverty_rate", "mean"),
    **{c: (c, "mean") for c in county.columns if c.startswith("share_")}).round(3)
region_mix = pd.crosstab(county["kmeans_cluster"], county["region"], normalize="index").round(3)
profile.to_csv(TABLE_DIR / "cluster_profile.csv")
region_mix.to_csv(TABLE_DIR / "cluster_region_mix.csv")
county.to_csv(PROCESSED_DIR / "county_clusters.csv", index=False)
print("\nCluster profile:\n", profile.T.to_string())
print("\nShare of each cluster's counties by region:\n", region_mix.to_string())

fig, ax = plt.subplots(figsize=(7, 4))
region_mix.plot.bar(stacked=True, ax=ax, colormap="Set2")
ax.set_xlabel("K-Means cluster"); ax.set_ylabel("Share of counties"); ax.set_title("Region makeup of each cluster")
ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
save_fig(fig, "cluster_region_mix")
