# Data

The input is a single joined CSV: **DepMap metabolomics** + **GDSC1/GDSC2 drug
sensitivity (AUC)**, one row per cancer cell line. It is provided here as 'meta_gcd1_and_2.csv'.
The settings below regenerate the exact export used. The pdf report also includes a screenshot of settings used in the Appendix section.

## What to download

From the **[DepMap Portal → Data → Custom Downloads](https://depmap.org/portal/)**
(or the Data Explorer), build a table with one row per cell line and the
following column groups:

| Column group | Source | Count |
|---|---|---|
| `depmap_id`, `cell_line_display_name` | model metadata | 2 |
| `lineage_1` … `lineage_6` | model metadata (lineage annotations) | — |
| `Metabolomics <metabolite>` | **Metabolomics** (Li et al., the 225-metabolite panel) | 225 |
| `Drug sensitivity AUC (Sanger GDSC1) …` | **Drug sensitivity AUC (Sanger GDSC1)** | 318 |
| `Drug sensitivity AUC (Sanger GDSC2) …` | **Drug sensitivity AUC (Sanger GDSC2)** | 175 |

The expected raw shape is **1259 rows × 725 columns**. Column order matters for
the positional slices in `src/data_prep.py`:

- index 2 → `lineage_1`
- indices 7–231 → the 225 metabolite columns
- indices 232+ → the 493 drug-response columns

## Where to put it

Save the export as:

```
data/meta_gcd1_and_2.csv
```

and point the notebook's `CSV_PATH` at it (the notebook defaults to this path).

## AUC convention

GDSC drug-response AUC is bounded in **[0, 1]**. **Lower = more sensitive**
(the drug suppresses the line); **higher = more resistant**. This direction is
load-bearing throughout the discovery stage.

## Citation

- **DepMap**, Broad Institute — metabolomics and cell-line annotations.
- **GDSC** (Genomics of Drug Sensitivity in Cancer), Sanger Institute — GDSC1/2.


