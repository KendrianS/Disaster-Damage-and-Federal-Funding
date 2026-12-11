"""
modeling_utils.py  
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import PROCESSED_DIR, RANDOM_SEED

# Groups features to compare which factors best predict damage and funding.
# Models are tested using each group separately.
# RPP is included in economics because it adjusts for cost of living,
# but it also affects the adjusted damage amounts.

HAZARD_NUM = ["event_count", "max_magnitude", "log_casualties"]   # severity
HAZARD_CAT = ["hazard_group"]                                     # type
GEO_CAT = ["region"]
ECON_NUM = ["log_income", "log_home_value", "log_population", "poverty_rate", "rpp"]


def load_master():
    return pd.read_csv(PROCESSED_DIR / "master.csv", dtype={"county_fips": str, "state_fips": str})


def build_preprocessor(num_cols, cat_cols, scale):
    """Fill gaps with the median (and optionally standardise).
    Categories: one-hot encode.  Trees do not need scaling; linear models do."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    parts = []
    if num_cols:
        parts.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(parts)


def make_pipeline(model, num_cols, cat_cols, scale=False):
    return Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scale)), ("model", model)])


def plot_permutation_importance(fitted_pipe, X_test, y_test, scoring, title, fig_name,
                                save_fig, max_rows=5000):
    """shuffle one original column at a time and measure how
    much the test score drops.  Bigger drop = the model relies on it more."""
    rng = np.random.RandomState(RANDOM_SEED)
    idx = rng.choice(len(X_test), size=min(max_rows, len(X_test)), replace=False)
    result = permutation_importance(fitted_pipe, X_test.iloc[idx], np.asarray(y_test)[idx],
                                    scoring=scoring, n_repeats=5, random_state=RANDOM_SEED,
                                    n_jobs=-1)
    imp = (pd.Series(result.importances_mean, index=X_test.columns)
             .sort_values())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp.plot.barh(ax=ax, color="#0F8B8D")
    ax.set_xlabel(f"Drop in {scoring} when column is shuffled")
    ax.set_title(title)
    save_fig(fig, fig_name)
    return imp.sort_values(ascending=False)
