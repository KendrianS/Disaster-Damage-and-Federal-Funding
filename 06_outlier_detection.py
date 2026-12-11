"""
06_outlier_detection.py  --  OUTLIER DETECTION (proposal: Isolation Forest)
This identifies disasters with unusually high damage compared to other
 disasters of the same type. It uses Isolation Forest to find the most 
 unusual 1% of events within each hazard group and keeps only those with 
 damage above that group's median. This helps identify extreme events without 
 comparing completely different types of disasters.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from config import (MIN_RECORDS_PER_HAZARD, OUTLIER_CONTAMINATION, RANDOM_SEED,
                    TABLE_DIR, save_fig)
from modeling_utils import load_master

FEATURES = ["log_damage", "event_count", "max_magnitude", "log_casualties", "log_home_value"]

df = load_master()
df = df[(df["damage_total"] > 0) & (df["damage_source"] == "NOAA")].copy()
df["is_outlier"] = False
df["anomaly_score"] = np.nan          # lower score = more unusual

# 1. One Isolation Forest per hazard group
for hazard, g in df.groupby("hazard_group"):
    if len(g) < MIN_RECORDS_PER_HAZARD:
        print(f"  skipping {hazard}: only {len(g)} records")
        continue
    X = g[FEATURES].fillna(g[FEATURES].median())
    forest = IsolationForest(n_estimators=300, contamination=OUTLIER_CONTAMINATION,
                             random_state=RANDOM_SEED, n_jobs=-1).fit(X)
    df.loc[g.index, "anomaly_score"] = forest.score_samples(X)
    flagged = forest.predict(X) == -1
    # keep only the HIGH-damage side: unusually small events are not the target
    high_side = g["log_damage"] > g["log_damage"].median()
    df.loc[g.index, "is_outlier"] = flagged & high_side.values
    print(f"  {hazard:20s} records={len(g):>7,}  outliers={(flagged & high_side.values).sum():>5,}")

out = df[df["is_outlier"]].copy()
print(f"\nTotal high-damage outliers: {len(out):,} of {len(df):,} records")

# 2. Which disasters are they?  (list the 25 most expensive)
cols = ["county_name", "region", "year", "hazard_group", "damage_total",
        "event_count", "max_magnitude", "casualties", "federal_funding", "anomaly_score"]
top = out.sort_values("damage_total", ascending=False)[cols].head(25)
top.to_csv(TABLE_DIR / "outliers_top25.csv", index=False)
print("\nTop 5 outliers:\n", top.head(5).round(2).to_string(index=False))

# 3. Where and what?  summary by hazard and region
by_hazard = df.groupby("hazard_group")["is_outlier"].agg(["sum", "mean"]).rename(
    columns={"sum": "outliers", "mean": "share"}).round(4)
by_region = df.groupby("region")["is_outlier"].agg(["sum", "mean"]).rename(
    columns={"sum": "outliers", "mean": "share"}).round(4)
by_hazard.to_csv(TABLE_DIR / "outliers_by_hazard.csv")
by_region.to_csv(TABLE_DIR / "outliers_by_region.csv")
print("\nOutliers by region:\n", by_region.to_string())

# Do the extreme events actually receive more federal money? (links back to goal)
funding_cmp = df.groupby("is_outlier")[["log_funding", "declared"]].mean().round(3)
funding_cmp.to_csv(TABLE_DIR / "outliers_funding_comparison.csv")
print("\nMean log funding / share declared, outlier vs normal:\n", funding_cmp.to_string())

# 4. Plots
hazards = sorted(df["hazard_group"].unique())
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=False)
for ax, hazard in zip(axes.ravel(), hazards):
    g = df[df["hazard_group"] == hazard]
    ax.scatter(g["event_count"], g["log_damage"], s=5, alpha=0.25, color="#9AA5B1")
    o = g[g["is_outlier"]]
    ax.scatter(o["event_count"], o["log_damage"], s=14, color="#E07A1F", label="Outlier")
    ax.set_title(hazard, fontsize=10)
    ax.set_xlabel("events in record"); ax.set_ylabel("log(1+damage)")
for ax in axes.ravel()[len(hazards):]:
    ax.axis("off")
axes.ravel()[0].legend(loc="lower right")
fig.suptitle("Isolation Forest outliers within each hazard group", y=1.0)
fig.tight_layout()
save_fig(fig, "outliers_by_hazard_scatter")

fig, ax = plt.subplots(figsize=(6, 4))
by_region["share"].mul(100).plot.bar(ax=ax, color="#0F8B8D")
ax.set_ylabel("% of damaging records flagged"); ax.set_title("Outlier rate by region")
save_fig(fig, "outliers_by_region")
