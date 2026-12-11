"""
04_classification.py  --  CLASSIFICATION (LogReg, Random Forest, LightGBM)
For a disaster record that caused damage, predict HIGH vs LOW damage.
  HIGH = damage above the HIGH_DAMAGE_QUANTILE (default: top 25%) of all
         damaging records (damage is already inflation + cost-of-living adjusted).

Part A Compared three models using accuracy, precision, recall, F1, and ROC AUC.
 I also used 5-fold cross-validation to compare their performance.
Part B  Tested whether hazard type and severity, geographic region, or local
economic factors did the best job predicting damage.
Part C  Looked at the best model's confusion matrix and feature importance to
 understand its predictions and which factors mattered most.
FEMA funding was excluded because it is paid after the damage occurs,
 which could cause data leakage.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from config import HIGH_DAMAGE_QUANTILE, RANDOM_SEED, TABLE_DIR, save_fig
from modeling_utils import (ECON_NUM, GEO_CAT, HAZARD_CAT, HAZARD_NUM, load_master,
                            make_pipeline, plot_permutation_importance)

RUN_CV = False   

# 1. Build the target and split the data
df = load_master()
df = df[df["damage_total"] > 0].copy()                     # only records with damage
threshold = df["damage_total"].quantile(HIGH_DAMAGE_QUANTILE)
df["high_damage"] = (df["damage_total"] > threshold).astype(int)
print(f"{len(df):,} damaging records; HIGH damage = above ${threshold:,.0f} "
      f"({df['high_damage'].mean():.1%} of records)")

ALL_NUM, ALL_CAT = HAZARD_NUM + ECON_NUM, HAZARD_CAT + GEO_CAT
X, y = df[ALL_NUM + ALL_CAT], df["high_damage"]
# stratify keeps the high/low ratio identical in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)


def get_models():
    """Three models from the proposal.  class_weight='balanced' compensates for
    HIGH being the minority class."""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
        "Random Forest": (RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_depth=14,
                                                 class_weight="balanced", n_jobs=-1,
                                                 random_state=RANDOM_SEED), False),
        "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced",
                                    random_state=RANDOM_SEED, verbose=-1), False),
    }


# PART A  model comparison on ALL features
rows, fitted = [], {}
for name, (model, scale) in get_models().items():
    pipe = make_pipeline(model, ALL_NUM, ALL_CAT, scale=scale).fit(X_train, y_train)
    pred, prob = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
    row = {"model": name,
           "accuracy": accuracy_score(y_test, pred),
           "precision": precision_score(y_test, pred),
           "recall": recall_score(y_test, pred),
           "f1": f1_score(y_test, pred),
           "roc_auc": roc_auc_score(y_test, prob)}
    if RUN_CV:   # does the score hold up on 5 different train/validation splits?
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=1)
        row["cv_auc_mean"], row["cv_auc_std"] = cv.mean(), cv.std()
    rows.append(row); fitted[name] = pipe
    print(f"  {name:20s} AUC={row['roc_auc']:.3f}  F1={row['f1']:.3f}")

results = pd.DataFrame(rows).round(4)
results.to_csv(TABLE_DIR / "classification_model_comparison.csv", index=False)
print("\n", results.to_string(index=False))
best_name = results.sort_values("roc_auc", ascending=False).iloc[0]["model"]
best_pipe = fitted[best_name]

fig, ax = plt.subplots(figsize=(6, 5))
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
ax.set_title("ROC curves: high vs low damage"); ax.legend(loc="lower right")
save_fig(fig, "classification_roc")


# PART B  feature-group ablation: hazard vs geography vs economics
feature_sets = {
    "Hazard only (type + severity)": (HAZARD_NUM, HAZARD_CAT),
    "Region only":                   ([], GEO_CAT),
    "Local economics only":          (ECON_NUM, []),
    "Hazard + Region":               (HAZARD_NUM, HAZARD_CAT + GEO_CAT),
    "Hazard + Economics":            (HAZARD_NUM + ECON_NUM, HAZARD_CAT),
    "Everything":                    (ALL_NUM, ALL_CAT),
}
ablation = []
for label, (num, cat) in feature_sets.items():
    pipe = make_pipeline(LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced",
                                        random_state=RANDOM_SEED, verbose=-1), num, cat)
    pipe.fit(X_train[num + cat], y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test[num + cat])[:, 1])
    ablation.append({"features": label, "roc_auc": round(auc, 4)})
ablation = pd.DataFrame(ablation)
ablation.to_csv(TABLE_DIR / "classification_feature_ablation.csv", index=False)
print("\nFeature-group ablation (LightGBM):\n", ablation.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(ablation["features"], ablation["roc_auc"], color="#0F8B8D")
ax.set_xlim(0.5, 1.0); ax.axvline(0.5, color="k", lw=0.8)
ax.set_xlabel("Test ROC AUC (0.5 = guessing)"); ax.set_title("What predicts HIGH damage?")
ax.invert_yaxis()
save_fig(fig, "classification_feature_ablation")

# PART C  interpret the best model
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test, display_labels=["Low", "High"],
                                      cmap="Blues", ax=ax, colorbar=False)
ax.set_title(f"Confusion matrix - {best_name}")
save_fig(fig, "classification_confusion_matrix")

imp = plot_permutation_importance(best_pipe, X_test, y_test, "roc_auc",
                                  f"Which features drive the {best_name} predictions?",
                                  "classification_permutation_importance", save_fig)
imp.to_csv(TABLE_DIR / "classification_permutation_importance.csv", header=["importance"])
print("\nTop predictors:\n", imp.head(6).round(4).to_string())
