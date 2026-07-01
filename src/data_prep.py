"""
Data loading, scaling, and filtering for the metabolomic drug-response pipeline.

Pipeline (matches the project methodology):
    1. Load the joined DepMap metabolomics + GDSC1/GDSC2 drug-response table.
    2. Keep only cell lines with a COMPLETE 225-metabolite panel  -> 927 lines.
    3. Standard-scale the 225 metabolites (each centered/scaled to its own dist).
    4. Drop cancer lineages (lineage_1) with < 10 cell lines  -> 902 lines, 20 lineages.
    5. Identify "valid" drugs: those with >= 50 observed AUC values -> 478 drugs.

AUC convention (GDSC): bounded [0, 1]; LOW AUC = sensitive, HIGH AUC = resistant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Column layout of the source CSV (verified against the file schema):
#   0  depmap_id
#   1  cell_line_display_name
#   2  lineage_1            <- cancer type used throughout
#   3  lineage_2
#   4  lineage_3
#   5  lineage_6
#   6  lineage_4
#   7:232  225 metabolite columns ("Metabolomics ...")
#   232:   493 drug-response columns ("Drug sensitivity AUC (Sanger GDSC1/2) ...")
METABOLITE_SLICE = slice(7, 232)
DRUG_SLICE = slice(232, None)
ID_COLS = ["depmap_id", "cell_line_display_name", "lineage_1", "lineage_3"]

MIN_LINEAGE_SAMPLES = 10   # drop lineages smaller than this
MIN_DRUG_AUC = 50          # a "valid" drug has at least this many observed AUC values
RANDOM_STATE = 6740


def load_raw(csv_path: str) -> pd.DataFrame:
    """Load the raw joined CSV exactly as downloaded from DepMap custom export."""
    return pd.read_csv(csv_path)


def get_metabolite_columns(data: pd.DataFrame) -> pd.Index:
    """The 225 metabolite feature columns."""
    return data.columns[METABOLITE_SLICE]


def get_drug_columns(data: pd.DataFrame) -> pd.Index:
    """All 493 drug-response (AUC) columns, before the >=50 validity filter."""
    return data.columns[DRUG_SLICE]


def build_modeling_frame(data: pd.DataFrame):
    """
    Build the scaled, lineage-filtered modeling matrix.

    Returns
    -------
    X_scaled : DataFrame
        902 x 225 standard-scaled metabolite matrix (index aligned to `data`),
        with two extra label columns 'lineage_1' and 'lineage_3' attached.
    metabolite_cols : Index
        The 225 metabolite column names.
    valid_cancers : Index
        The 20 lineages retained (>= MIN_LINEAGE_SAMPLES cell lines).
    """
    metabolite_cols = get_metabolite_columns(data)

    # Step 1-2: keep rows with a complete metabolite panel (lineage_1 + 225 mets).
    lineage_block = data.iloc[:, [2] + list(range(7, 232))].dropna(how="any")

    # Step 3: scale metabolites only (labels excluded from scaling).
    X = lineage_block.drop(columns=["lineage_1"])
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=X.columns, index=X.index
    )

    # Re-attach labels (lineage_1 = cancer type; lineage_3 retained for reference).
    X_scaled["lineage_1"] = lineage_block["lineage_1"]
    X_scaled["lineage_3"] = data.loc[lineage_block.index, "lineage_3"]

    # Step 4: drop lineages with < 10 samples.
    counts = X_scaled["lineage_1"].value_counts()
    valid_cancers = counts[counts >= MIN_LINEAGE_SAMPLES].index
    X_scaled = X_scaled[X_scaled["lineage_1"].isin(valid_cancers)]

    return X_scaled, metabolite_cols, valid_cancers


def get_valid_drugs(data: pd.DataFrame, X_scaled: pd.DataFrame,
                    valid_cancers: pd.Index):
    """
    Identify drugs with >= MIN_DRUG_AUC observed AUC values among the
    metabolite-complete, valid-lineage cell lines, and return both the
    drug list and the `filtered` frame the regression stage trains on.

    Note (kept faithful to the original analysis): each drug column is treated
    as an independent experiment. Drugs appearing in both GDSC1 and GDSC2
    (e.g. APO866) are NOT de-duplicated; they are modeled separately.
    """
    metabolite_cols = get_metabolite_columns(data)
    metab_only = X_scaled[metabolite_cols]
    full_metabolite_mask = metab_only.notna().all(axis=1)

    filtered = data[
        data["lineage_1"].isin(valid_cancers) & full_metabolite_mask
    ]

    drug_cols = get_drug_columns(data)
    total_counts = filtered[drug_cols].count()
    valid_drugs = total_counts[total_counts >= MIN_DRUG_AUC].index

    return valid_drugs, filtered


def summary(data, X_scaled, valid_cancers, valid_drugs) -> dict:
    """Headline dataset numbers, for sanity-checking against the report."""
    return {
        "raw_rows": len(data),
        "metabolite_complete_rows": int(
            data.iloc[:, list(range(7, 232))].dropna(how="any").shape[0]
        ),
        "modeling_cell_lines": len(X_scaled),
        "n_lineages": len(valid_cancers),
        "n_drug_columns_total": len(get_drug_columns(data)),
        "n_valid_drugs": len(valid_drugs),
    }
