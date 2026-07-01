"""
Per-drug regression: predict drug-response AUC from the 225 metabolites.

For each valid drug (>= 50 observed AUC values) we fit TWO regressors:
  * LASSO (LassoCV)              - linear, sparse; evaluated by held-out test R2
  * Random Forest Regressor      - non-linear; evaluated by out-of-bag R2

Each yields a normalized |coefficient| / importance vector over the 225
metabolites. They are fused per-drug into a consensus fingerprint, weighting
each model by its (non-negative) R2:

    consensus_d = w_lasso * fp_lasso,d  +  w_rf * fp_rf,d
    w_lasso = R2_lasso / (R2_lasso + R2_rf),  negatives clipped to 0.

The per-drug loop over 478 drugs is the expensive step, so results are cached.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .data_prep import RANDOM_STATE


def build_drug_datasets(filtered: pd.DataFrame, valid_drugs: pd.Index,
                        metabolite_cols: pd.Index) -> dict:
    """For each drug -> (X metabolites, y AUC) over rows with an observed AUC."""
    datasets = {}
    for drug in valid_drugs:
        y = filtered[drug]
        mask = y.notna()
        datasets[drug] = (filtered.loc[mask, metabolite_cols], y[mask])
    return datasets


def _fit_lasso(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    model = LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=10000, n_jobs = -1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    coef = pd.Series(model.coef_, index=X.columns)
    coef_norm = coef.abs() / coef.abs().sum() if coef.abs().sum() else coef * 0
    return {
        "model": model,
        "test_r2": r2_score(y_te, pred),
        "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "coef": coef,
        "coef_norm": coef_norm,
    }


def _fit_rf(X, y):
    model = RandomForestRegressor(
        n_estimators=1000, random_state=RANDOM_STATE, n_jobs=-1,
        oob_score=True, min_samples_leaf=3, max_features="sqrt",
    )
    model.fit(X, y)
    imp = pd.Series(model.feature_importances_, index=X.columns)
    return {
        "model": model,
        "oob_r2": model.oob_score_,
        "oob_rmse": float(np.sqrt(mean_squared_error(y, model.oob_prediction_))),
        "importance_norm": imp / imp.sum(),
    }


def fit_all_drug_models(drug_datasets: dict,
                        cache_path: str | None = None,
                        verbose: bool = True):
    """
    Fit LASSO + RF for every drug. Cached to `cache_path` (pickle) on first run;
    loaded from cache on subsequent runs. Delete the cache file to force a
    full recompute from scratch.
    """
    if cache_path and os.path.exists(cache_path):
        if verbose:
            print(f"Loading cached drug models from {cache_path}")
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    lasso_results, rf_results = {}, {}
    n = len(drug_datasets)
    for i, (drug, (X, y)) in enumerate(drug_datasets.items(), 1):
        lasso_results[drug] = _fit_lasso(X, y)
        rf_results[drug] = _fit_rf(X, y)
        if verbose and (i % 50 == 0 or i == n):
            print(f"  fit {i}/{n} drugs")

    out = {"lasso": lasso_results, "rf": rf_results}
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(out, fh)
        if verbose:
            print(f"Cached drug models to {cache_path}")
    return out


def summarize_lasso(lasso_results: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {d: {"test_r2": r["test_r2"], "test_rmse": r["test_rmse"]}
         for d, r in lasso_results.items()}
    ).T


def summarize_rf(rf_results: dict, drug_datasets: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {d: {"oob_r2": r["oob_r2"], "oob_rmse": r["oob_rmse"],
             "n_samples": len(drug_datasets[d][0])}
         for d, r in rf_results.items()}
    ).T


def build_drug_consensus(lasso_results: dict, rf_results: dict) -> dict:
    """Per-drug R2-weighted consensus fingerprint (drugs with no signal dropped)."""
    consensus = {}
    for drug in lasso_results:
        l_r2 = max(lasso_results[drug]["test_r2"], 0)
        r_r2 = max(rf_results[drug]["oob_r2"], 0)
        if l_r2 + r_r2 == 0:
            continue
        w_l = l_r2 / (l_r2 + r_r2)
        w_r = r_r2 / (l_r2 + r_r2)
        consensus[drug] = (
            w_l * lasso_results[drug]["coef_norm"]
            + w_r * rf_results[drug]["importance_norm"]
        )
    return consensus
