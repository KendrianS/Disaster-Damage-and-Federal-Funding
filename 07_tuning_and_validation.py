"""
07_tuning_and_validation.py  --  HONEST VALIDATION + HYPERPARAMETER TUNING
This checks whether the models perform well on counties and years they
 haven't seen before. It compares random splits, county-based splits, 
 and future-year testing to make sure the results are reliable.

It also uses randomized search to find better model settings for 
classification and regression. The tuned models are compared against
 the default models to see if performance improves.
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     RandomizedSearchCV, StratifiedKFold, cross_val_score)
from config import HIGH_DAMAGE_QUANTILE, RANDOM_SEED, TABLE_DIR, save_fig
from modeling_utils import (ECON_NUM, GEO_CAT, HAZARD_CAT, HAZARD_NUM, load_master,
                            make_pipeline)

QUICK = False
N_FOLDS = 5
N_ITER = {"lgbm": 30, "rf": 10, "logreg": 8}      # random-search draws per model
if QUICK:
    N_FOLDS = 3
    N_ITER = {k: 3 for k in N_ITER}

TRAIN_END_YEAR = 2018                              # temporal split: <=2018 train, later test
best_params = {}


def to_py(o):
    return o.item() if hasattr(o, "item") else str(o)


# Setup: same target as 04_classification.py
df = load_master()
df = df[df["damage_total"] > 0].copy()
threshold = df["damage_total"].quantile(HIGH_DAMAGE_QUANTILE)
df["high_damage"] = (df["damage_total"] > threshold).astype(int)
ALL_NUM, ALL_CAT = HAZARD_NUM + ECON_NUM, HAZARD_CAT + GEO_CAT
X, y, county = df[ALL_NUM + ALL_CAT], df["high_damage"], df["county_fips"]
print(f"{len(df):,} damaging records, {county.nunique():,} counties; "
      f"HIGH damage = above ${threshold:,.0f} ({y.mean():.1%} of records)")


def lgbm_clf(**kw):
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced",
                          random_state=RANDOM_SEED, verbose=-1, **kw)

# PART 1  Feature-group ablation under three validation schemes
print("\n=== PART 1: ablation under random / county-grouped / temporal validation ===")
feature_sets = {
    "Hazard only (type + severity)": (HAZARD_NUM, HAZARD_CAT),
    "Region only":                   ([], GEO_CAT),
    "Local economics only":          (ECON_NUM, []),
    "Hazard + Region":               (HAZARD_NUM, HAZARD_CAT + GEO_CAT),
    "Hazard + Economics":            (HAZARD_NUM + ECON_NUM, HAZARD_CAT),
    "Everything":                    (ALL_NUM, ALL_CAT),
}
is_train_t = (df["year"] <= TRAIN_END_YEAR).values
print(f"Temporal split: {is_train_t.sum():,} train records (<= {TRAIN_END_YEAR}), "
      f"{(~is_train_t).sum():,} test records")

rows = []
for label, (num, cat) in feature_sets.items():
    cols = num + cat
    pipe = make_pipeline(lgbm_clf(), num, cat)
    rand = cross_val_score(pipe, X[cols], y, scoring="roc_auc",
                           cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED))
    grp = cross_val_score(pipe, X[cols], y, scoring="roc_auc",
                          cv=GroupKFold(N_FOLDS), groups=county)
    pipe.fit(X.loc[is_train_t, cols], y[is_train_t])
    temporal = roc_auc_score(y[~is_train_t], pipe.predict_proba(X.loc[~is_train_t, cols])[:, 1])
    rows.append({"features": label,
                 "random_cv_auc": rand.mean(), "random_cv_std": rand.std(),
                 "county_group_cv_auc": grp.mean(), "county_group_cv_std": grp.std(),
                 "temporal_auc": temporal})
    print(f"  {label:32s} random={rand.mean():.3f}  county-grouped={grp.mean():.3f}  temporal={temporal:.3f}")
part1 = pd.DataFrame(rows).round(4)
part1.to_csv(TABLE_DIR / "validation_ablation_by_cv_scheme.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.8))
pos = np.arange(len(part1)); w = 0.27
ax.barh(pos - w, part1["random_cv_auc"], w, label="Random CV", color="#9AA5B1")
ax.barh(pos,     part1["county_group_cv_auc"], w, label="Unseen counties (grouped CV)", color="#0F8B8D")
ax.barh(pos + w, part1["temporal_auc"], w, label="Future years (2019-2022)", color="#E07A1F")
ax.set_yticks(pos); ax.set_yticklabels(part1["features"]); ax.invert_yaxis()
ax.set_xlim(0.5, 1.0); ax.axvline(0.5, color="k", lw=0.8)
ax.set_xlabel("ROC AUC (0.5 = guessing)")
ax.set_title("Does the result hold on unseen counties and future years?")
ax.legend(loc="lower right", fontsize=8)
save_fig(fig, "validation_ablation_by_cv_scheme")


# PART 2  Tune the three classifiers (search on county-grouped CV, test on unseen counties)
print("\n=== PART 2: tuning classifiers ===")
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
tr, te = next(split.split(X, y, groups=county))
X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
g_tr = county.iloc[tr]
print(f"Train {len(tr):,} records / test {len(te):,} records; "
      f"counties shared between them: {len(set(county.iloc[tr]) & set(county.iloc[te]))}")

models = {
    # name: (default model, scale?, base model for the search, search space, n_iter key)
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced"), True,
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        {"model__C": loguniform(0.01, 100)}, "logreg"),
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_depth=14,
                               class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED), False,
        RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED),
        {"model__n_estimators": randint(100, 300), "model__max_depth": randint(6, 21),
         "model__min_samples_leaf": randint(1, 21), "model__max_features": uniform(0.3, 0.7)}, "rf"),
    "LightGBM": (
        lgbm_clf(), False,
        lgbm_clf(subsample_freq=1),        # subsample only takes effect when bagging is on
        {"model__n_estimators": randint(200, 1000), "model__learning_rate": loguniform(0.01, 0.2),
         "model__num_leaves": randint(15, 127), "model__min_child_samples": randint(10, 100),
         "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.6, 0.4),
         "model__reg_lambda": loguniform(1e-2, 10)}, "lgbm"),
}


def clf_scores(pipe):
    pred, prob = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
    return {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, prob)}


rows = []
for name, (default_model, scale, base_model, space, key) in models.items():
    t0 = time.time()
    default = make_pipeline(default_model, ALL_NUM, ALL_CAT, scale=scale).fit(X_tr, y_tr)
    cv_default = cross_val_score(make_pipeline(default_model, ALL_NUM, ALL_CAT, scale=scale),
                                 X_tr, y_tr, scoring="roc_auc", cv=GroupKFold(N_FOLDS), groups=g_tr).mean()
    rows.append({"model": name, "version": "default", "cv_auc": cv_default, **clf_scores(default)})

    search = RandomizedSearchCV(make_pipeline(base_model, ALL_NUM, ALL_CAT, scale=scale), space,
                                n_iter=N_ITER[key], scoring="roc_auc", cv=GroupKFold(N_FOLDS),
                                random_state=RANDOM_SEED)
    search.fit(X_tr, y_tr, groups=g_tr)
    rows.append({"model": name, "version": "tuned", "cv_auc": search.best_score_, **clf_scores(search)})
    best_params[f"classification/{name}"] = {k.replace("model__", ""): v
                                             for k, v in search.best_params_.items()}
    print(f"  {name:20s} default AUC={rows[-2]['roc_auc']:.3f} -> tuned AUC={rows[-1]['roc_auc']:.3f} "
          f"({time.time() - t0:.0f}s)")
part2 = pd.DataFrame(rows).round(4)
part2.to_csv(TABLE_DIR / "tuning_classification_results.csv", index=False)
print("\n", part2.to_string(index=False))

# PART 3  Regression: LightGBM default vs tuned, scored on unseen counties
print("\n=== PART 3: regression (LightGBM) ===")
reg_space = {"model__n_estimators": randint(200, 1000), "model__learning_rate": loguniform(0.01, 0.2),
             "model__num_leaves": randint(15, 127), "model__min_child_samples": randint(10, 100),
             "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.6, 0.4),
             "model__reg_lambda": loguniform(1e-2, 10)}


def lgbm_reg(**kw):
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=RANDOM_SEED,
                         verbose=-1, **kw)


def tune_regression(data, target, num, cat, title):
    Xr, yr, gr = data[num + cat], data[target], data["county_fips"]
    tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
                      .split(Xr, yr, groups=gr))
    Xa, Xb, ya, yb = Xr.iloc[tr_i], Xr.iloc[te_i], yr.iloc[tr_i], yr.iloc[te_i]
    ga = gr.iloc[tr_i]
    print(f"\n{title}: {len(data):,} records ({len(tr_i):,} train / {len(te_i):,} test, unseen counties)")

    def scores(model):
        p = model.predict(Xb)
        return {"test_rmse": np.sqrt(mean_squared_error(yb, p)),
                "test_mae": mean_absolute_error(yb, p), "test_r2": r2_score(yb, p)}

    default = make_pipeline(lgbm_reg(), num, cat)
    r2_random = cross_val_score(default, Xa, ya, scoring="r2",
                                cv=KFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED)).mean()
    r2_group = cross_val_score(default, Xa, ya, scoring="r2", cv=GroupKFold(N_FOLDS), groups=ga).mean()
    default.fit(Xa, ya)
    search = RandomizedSearchCV(make_pipeline(lgbm_reg(subsample_freq=1), num, cat), reg_space,
                                n_iter=N_ITER["lgbm"], scoring="r2", cv=GroupKFold(N_FOLDS),
                                random_state=RANDOM_SEED)
    search.fit(Xa, ya, groups=ga)
    best_params[f"regression/{title}"] = {k.replace("model__", ""): v
                                          for k, v in search.best_params_.items()}
    out = [{"question": title, "version": "default", "cv_r2_random": r2_random,
            "cv_r2_county_group": r2_group, **scores(default)},
           {"question": title, "version": "tuned", "cv_r2_random": np.nan,
            "cv_r2_county_group": search.best_score_, **scores(search)}]
    print(f"  R2: random CV={r2_random:.3f}, county-grouped CV={r2_group:.3f}; "
          f"test default={out[0]['test_r2']:.3f} -> tuned={out[1]['test_r2']:.3f}")
    return out


master = load_master()
reg_rows = []
damage_df = master[master["damage_total"] > 0]
reg_rows += tune_regression(damage_df, "log_damage", HAZARD_NUM + ECON_NUM,
                            HAZARD_CAT + GEO_CAT, "Q1 Damage")
funding_df = master[(master["federal_funding"] > 0) & (master["damage_source"] == "NOAA")
                    & (master["damage_total"] > 0)].copy()
reg_rows += tune_regression(funding_df, "log_funding",
                            ["log_damage"] + HAZARD_NUM + ECON_NUM + ["declared"],
                            HAZARD_CAT + GEO_CAT, "Q2 Funding")
part3 = pd.DataFrame(reg_rows).round(4)
part3.to_csv(TABLE_DIR / "tuning_regression_results.csv", index=False)
print("\n", part3.to_string(index=False))

with open(TABLE_DIR / "tuning_best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=to_py)
print("\nSaved tables to outputs/tables/ and best parameters to tuning_best_params.json")
