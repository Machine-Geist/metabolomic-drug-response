"""
Discovery stage: link drug fingerprints to lineage fingerprints, surface
lineage-specific candidate drugs, and impute missing AUC values.

Logic:
  1. Correlate each drug's consensus metabolic fingerprint with each lineage's
     consensus fingerprint -> a (drug x lineage) correlation matrix.
  2. For a drug-lineage pair, compute (lineage median AUC - global median AUC).
     Negative = that lineage is MORE sensitive than average.
  3. Candidates = fingerprint-aligned (corr > 0.30) AND more sensitive
     (delta AUC < -0.05). The overwhelming majority land in Lymphoid.
  4. Impute AUC for untested cell lines via the R2-weighted LASSO+RF consensus,
     flag linear extrapolations outside [0, 1], and surface standout
     (model-agreeing, sensitive) Lymphoid predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def drug_lineage_correlation(consensus_fingerprints: dict,
                             consensus_matrix: pd.DataFrame) -> pd.DataFrame:
    """(drug x lineage) Pearson correlation of consensus metabolite fingerprints."""
    rows = {}
    for drug, drug_fp in consensus_fingerprints.items():
        rows[drug] = {
            lineage: (0.0 if drug_fp.std() == 0 or lin_fp.std() == 0
                      else drug_fp.corr(lin_fp))
            for lineage, lin_fp in consensus_matrix.items()
        }
    return pd.DataFrame(rows).T.dropna(how="all")


def lineage_auc_summary(filtered: pd.DataFrame, drug_lineage_corr: pd.DataFrame,
                        valid_cancers: pd.Index) -> pd.DataFrame:
    """Per drug-lineage: n cells, median/mean AUC, and fingerprint correlation."""
    drug_cols = drug_lineage_corr.index
    auc = filtered[list(drug_cols)].copy()
    auc["lineage_1"] = filtered["lineage_1"]

    rows = []
    for drug in drug_cols:
        for lineage in valid_cancers:
            vals = auc.loc[auc["lineage_1"] == lineage, drug].dropna()
            if len(vals) == 0:
                continue
            rows.append({
                "drug": drug, "lineage": lineage, "n_cells": len(vals),
                "auc_median": vals.median(), "auc_mean": vals.mean(),
                "corr_fingerprint": drug_lineage_corr.loc[drug, lineage],
            })
    summary = pd.DataFrame(rows)

    global_median = summary.groupby("drug")["auc_median"].median()
    summary["delta_auc_vs_global"] = (
        summary["auc_median"] - summary["drug"].map(global_median)
    )
    return summary


def select_candidates(summary: pd.DataFrame,
                      corr_threshold: float = 0.30,
                      delta_threshold: float = -0.05) -> pd.DataFrame:
    """Fingerprint-aligned AND lineage-sensitive drug-lineage pairs."""
    return summary[
        (summary["corr_fingerprint"] > corr_threshold)
        & (summary["delta_auc_vs_global"] < delta_threshold)
    ]


def impute_missing_auc(valid_drugs, lasso_results, rf_results,
                       metabolism_scaled, filtered, data) -> pd.DataFrame:
    """
    Predict AUC for cell lines that have metabolic data but no observed AUC
    for a given drug, via the same R2-weighted LASSO+RF consensus. Linear
    extrapolations outside [0, 1] are flagged (then clipped).
    """
    preds = {}
    for drug in valid_drugs:
        if drug not in lasso_results or drug not in rf_results:
            continue
        y_known = filtered[drug]
        missing_idx = metabolism_scaled.index[
            metabolism_scaled.index.isin(y_known[y_known.isna()].index)
        ]
        if len(missing_idx) == 0:
            continue

        X_missing = metabolism_scaled.loc[missing_idx]
        lasso_pred = lasso_results[drug]["model"].predict(X_missing)
        rf_pred = rf_results[drug]["model"].predict(X_missing)

        l_r2 = max(lasso_results[drug]["test_r2"], 0)
        r_r2 = max(rf_results[drug]["oob_r2"], 0)
        if l_r2 + r_r2 == 0:
            continue
        w_l, w_r = l_r2 / (l_r2 + r_r2), r_r2 / (l_r2 + r_r2)

        preds[drug] = pd.DataFrame({
            "cell_line": data.loc[missing_idx, "cell_line_display_name"].values,
            "lineage_1": data.loc[missing_idx, "lineage_1"].values,
            "drug": drug,
            "lasso_pred": lasso_pred,
            "rf_pred": rf_pred,
            "consensus_pred": w_l * lasso_pred + w_r * rf_pred,
            "lasso_r2": l_r2, "rf_r2": r_r2,
        }, index=missing_idx)

    out = pd.concat(preds.values(), ignore_index=True)
    out["lasso_extrapolated"] = (out["lasso_pred"] < 0) | (out["lasso_pred"] > 1)
    out["lasso_pred"] = out["lasso_pred"].clip(0, 1)
    out["consensus_pred"] = out["consensus_pred"].clip(0, 1)
    return out


def standout_predictions(novel_predictions: pd.DataFrame,
                         candidate_drugs, lineage: str = "Lymphoid",
                         r2_threshold: float = 0.10,
                         agreement_threshold: float = 0.40,
                         sensitivity_threshold: float = 0.40) -> pd.DataFrame:
    """
    Filter imputed predictions to high-confidence, sensitive, model-agreeing
    calls for the target lineage and candidate drugs.
    """
    df = novel_predictions[
        ((novel_predictions["lasso_r2"] >= r2_threshold)
         | (novel_predictions["rf_r2"] >= r2_threshold))
        & (~novel_predictions["lasso_extrapolated"])
        & (novel_predictions["lineage_1"] == lineage)
        & (novel_predictions["drug"].isin(candidate_drugs))
    ].copy()

    df["model_agreement"] = (df["lasso_pred"] - df["rf_pred"]).abs()
    return df[
        (df["model_agreement"] < agreement_threshold)
        & (df["consensus_pred"] < sensitivity_threshold)
        & (df["lasso_r2"] >= r2_threshold)
        & (df["rf_r2"] >= r2_threshold)
    ].sort_values("consensus_pred")
