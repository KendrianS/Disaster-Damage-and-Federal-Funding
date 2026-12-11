"""
05_regression.py  --  REGRESSION (Linear Regression, Random Forest, LightGBM)
Two regression models were used to answer two questions. Both target variables
 were log-transformed because damage and funding amounts are highly skewed.
- Q1 – Damage: Predicts disaster damage using hazard type and severity, 
region, and local economic factors.
- Q2 – FEMA Funding: Predicts federal funding using damage amount, hazard type, 
region, local economics, and whether the disaster was officially declared.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from config import RANDOM_SEED, TABLE_DIR, save_fig
from modeling_utils import (ECON_NUM, GEO_CAT, HAZARD_CAT, HAZARD_NUM, load_master,
                            make_pipeline, plot_permutation_importance)


def get_models():
    return {
        "Linear Regression": (LinearRegression(), True),
        "Random Forest": (RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_depth=14,
                                                n_jobs=-1, random_state=RANDOM_SEED), False),
        "LightGBM": (LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                   random_state=RANDOM_SEED, verbose=-1), False),
    }


def score(y_true, y_pred):
    return {"rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred)}


def run_question(df, target, feature_sets, tag, title):
    """Fit all models on the full feature set, then do the feature-group ablation."""
    full_num, full_cat = feature_sets["Everything"]
    X, y = df[full_num + full_cat], df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
    print(f"\n=== {title}: {len(df):,} records ===")

    # (a) model comparison
    rows, fitted = [], {}
    for name, (model, scale) in get_models().items():
        pipe = make_pipeline(model, full_num, full_cat, scale=scale).fit(X_tr, y_tr)
        rows.append({"model": name, **score(y_te, pipe.predict(X_te))})
        fitted[name] = pipe
    comp = pd.DataFrame(rows).round(4)
    comp.to_csv(TABLE_DIR / f"regression_{tag}_model_comparison.csv", index=False)
    print(comp.to_string(index=False))
    best_name = comp.sort_values("r2", ascending=False).iloc[0]["model"]
    best = fitted[best_name]

    # predicted vs actual for the best model (points on the diagonal = perfect)
    pred = best.predict(X_te)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_te, pred, s=6, alpha=0.3, color="#1F2A44")
    lims = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel(f"Actual {target}"); ax.set_ylabel(f"Predicted {target}")
    ax.set_title(f"{title}: {best_name}")
    save_fig(fig, f"regression_{tag}_pred_vs_actual")

    # (b) feature-group ablation (LightGBM) 
    ab = []
    for label, (num, cat) in feature_sets.items():
        pipe = make_pipeline(LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                           random_state=RANDOM_SEED, verbose=-1), num, cat)
        pipe.fit(X_tr[num + cat], y_tr)
        ab.append({"features": label, "r2": round(r2_score(y_te, pipe.predict(X_te[num + cat])), 4)})
    ab = pd.DataFrame(ab)
    ab.to_csv(TABLE_DIR / f"regression_{tag}_feature_ablation.csv", index=False)
    print("\nFeature-group ablation (R^2, LightGBM):\n", ab.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(ab["features"], ab["r2"], color="#0F8B8D"); ax.invert_yaxis()
    ax.set_xlabel("Test R^2"); ax.set_title(f"{title}: what explains the amount?")
    save_fig(fig, f"regression_{tag}_feature_ablation")

    # (c) interpretation
    imp = plot_permutation_importance(best, X_te, y_te, "r2", f"{title}: feature importance",
                                      f"regression_{tag}_permutation_importance", save_fig)
    imp.to_csv(TABLE_DIR / f"regression_{tag}_permutation_importance.csv", header=["importance"])
    print("Top predictors:\n", imp.head(5).round(4).to_string())



master = load_master()

# Q1: damage 
damage_df = master[master["damage_total"] > 0]
q1_sets = {
    "Hazard only (type + severity)": (HAZARD_NUM, HAZARD_CAT),
    "Region only":                   ([], GEO_CAT),
    "Local economics only":          (ECON_NUM, []),
    "Hazard + Region":               (HAZARD_NUM, HAZARD_CAT + GEO_CAT),
    "Hazard + Economics":            (HAZARD_NUM + ECON_NUM, HAZARD_CAT),
    "Everything":                    (HAZARD_NUM + ECON_NUM, HAZARD_CAT + GEO_CAT),
}
run_question(damage_df, "log_damage", q1_sets, "damage", "Q1 Damage")

# Q2: funding 
funding_df = master[(master["federal_funding"] > 0) & (master["damage_source"] == "NOAA")
                    & (master["damage_total"] > 0)].copy()
DMG = ["log_damage"]
q2_sets = {
    "Damage only":                    (DMG, []),
    "Damage + Hazard type":           (DMG, HAZARD_CAT),
    "Damage + Hazard + Region":       (DMG, HAZARD_CAT + GEO_CAT),
    "Damage + Economics":             (DMG + ECON_NUM, []),
    "Everything":                     (DMG + HAZARD_NUM + ECON_NUM + ["declared"], HAZARD_CAT + GEO_CAT),
}
run_question(funding_df, "log_funding", q2_sets, "funding", "Q2 Funding")

# Does funding rise with damage the same way in every region? 
fig, ax = plt.subplots(figsize=(7, 5))
sample = funding_df.sample(min(len(funding_df), 15000), random_state=RANDOM_SEED)
sns.scatterplot(data=sample, x="log_damage", y="log_funding", hue="region", s=8, alpha=0.4, ax=ax)
for region, g in sample.groupby("region"):                 # one trend line per region
    slope, intercept = np.polyfit(g["log_damage"], g["log_funding"], 1)
    xs = np.array([g["log_damage"].min(), g["log_damage"].max()])
    ax.plot(xs, slope * xs + intercept, lw=2)
ax.set_xlabel("log(1 + damage)"); ax.set_ylabel("log(1 + federal funding)")
ax.set_title("Funding vs damage by region")
save_fig(fig, "regression_funding_vs_damage_by_region")
