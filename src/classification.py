"""
Cancer-type classification from metabolic profiles, and construction of
per-lineage "consensus metabolic fingerprints".

Two model families are trained on the SAME stratified 75/25 split:
  * One-vs-Rest Random Forest  (non-linear, captures interactions)
  * Multinomial Elastic-Net logistic regression (linear, sparse)

Each yields a normalized 225-metabolite importance vector per lineage. These
are fused into a consensus fingerprint, weighting each model by its own
test F1 on that lineage:

    consensus_c = (F1_RF,c * fp_RF,c  +  F1_EN,c * fp_EN,c)   then normalized

so a model only influences a lineage's fingerprint to the extent it can
actually classify that lineage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .data_prep import RANDOM_STATE


def make_split(X_scaled: pd.DataFrame, valid_cancers: pd.Index):
    """Stratified 75/25 split on the metabolite matrix (labels = lineage_1)."""
    metabolism = X_scaled.drop(columns=["lineage_3", "lineage_1"])
    y = X_scaled["lineage_1"]
    mask = y.isin(valid_cancers)
    X_train, X_test, y_train, y_test = train_test_split(
        metabolism[mask], y[mask],
        test_size=0.25, random_state=RANDOM_STATE, stratify=y[mask],
    )
    return metabolism, X_train, X_test, y_train, y_test


def global_random_forest(X_train, y_train, X_test, y_test):
    """A single multiclass RF over all lineages. Returns model + importance vector."""
    rf = RandomForestClassifier(
        n_estimators=1000, random_state=RANDOM_STATE,
        oob_score=True, n_jobs=-1, class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    importance = (
        pd.Series(rf.feature_importances_, index=X_train.columns)
        .pipe(lambda s: s / s.sum())
    )
    metrics = {"oob_accuracy": rf.oob_score_,
               "test_accuracy": rf.score(X_test, y_test)}
    return rf, importance, metrics


def ovr_random_forest(X_train, y_train, X_test, y_test, valid_cancers):
    """
    One-vs-Rest RF: a separate binary forest per lineage. For each lineage we
    record positive-class F1/precision/recall and a normalized importance vector.
    """
    importance = {}      # lineage -> normalized 225-vector
    metrics = {}         # lineage -> dict of scores

    for cancer in valid_cancers:
        y_tr = (y_train == cancer).astype(int)
        y_te = (y_test == cancer).astype(int)

        rf = RandomForestClassifier(
            n_estimators=1000, random_state=RANDOM_STATE,
            class_weight="balanced", oob_score=True, n_jobs=-1,
        )
        rf.fit(X_train, y_tr)
        report = classification_report(
            y_te, rf.predict(X_test), output_dict=True, zero_division=0
        )

        imp = pd.Series(rf.feature_importances_, index=X_train.columns)
        importance[cancer] = imp / imp.sum()
        metrics[cancer] = {
            "f1": report["1"]["f1-score"],
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "oob_accuracy": rf.oob_score_,
        }

    return importance, pd.DataFrame(metrics).T


def elastic_net(X_train, y_train, X_test, y_test):
    """
    Multinomial Elastic-Net logistic regression with internal CV over C and
    the L1/L2 mix. Returns the per-lineage normalized |coefficient| vectors,
    a full classification report, and the fitted model.
    """
    enet_kwargs = dict(
        Cs=10, cv=5, penalty="elasticnet", solver="saga",
        l1_ratios=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        max_iter=5000, n_jobs=-1, random_state=RANDOM_STATE,
    )
    # Multinomial is the default for multiclass with the saga solver in current
    # scikit-learn (the explicit multi_class='multinomial' from the original analysis
    # was deprecated in 1.5); behavior is unchanged.
 
    enet = LogisticRegressionCV(**enet_kwargs)
    enet.fit(X_train, y_train)

    coef = pd.DataFrame(enet.coef_, columns=X_train.columns, index=enet.classes_)
    importance = coef.abs()
    importance = importance.div(importance.sum(axis=1), axis=0)  # row-normalize

    report = classification_report(
        y_test, enet.predict(X_test), output_dict=True, zero_division=0
    )
    return enet, importance, pd.DataFrame(report).T


def build_consensus(ovr_importance: dict, ovr_metrics: pd.DataFrame,
                    enet_importance: pd.DataFrame, enet_report: pd.DataFrame,
                    valid_cancers: pd.Index) -> pd.DataFrame:
    """
    Fuse RF and ENet importance vectors into a per-lineage consensus,
    weighting each model by its test F1 on that lineage, then column-normalize.

    Returns a (225 metabolites x 20 lineages) consensus matrix.
    """
    # RF importance matrix (metabolites x lineages)
    rf_matrix = pd.DataFrame(
        {c: ovr_importance[c] for c in ovr_importance}
    ).fillna(0)

    # ENet importance matrix aligned to the same axes
    enet_matrix = enet_importance.T.loc[rf_matrix.index, rf_matrix.columns]

    rf_f1 = ovr_metrics["f1"].reindex(valid_cancers).fillna(0)
    enet_f1 = enet_report.reindex(valid_cancers)["f1-score"].fillna(0)

    consensus = pd.DataFrame(index=rf_matrix.index, columns=rf_matrix.columns,
                             dtype=float)
    for c in rf_matrix.columns:
        consensus[c] = rf_f1[c] * rf_matrix[c] + enet_f1[c] * enet_matrix[c]

    # Column-normalize so each lineage fingerprint sums to 1.
    consensus = consensus.div(consensus.sum(axis=0), axis=1)
    return consensus
