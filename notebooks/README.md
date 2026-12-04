# Seq2Kd Reproducibility Notebooks

This directory contains self-contained Jupyter notebooks for reproducing the main figures of the Seq2Kd manuscript. Each figure folder includes:

- `*.ipynb`: Executed notebook with both model inference / downstream statistical computation code and figure plotting code.
- `data/`: Lightweight inputs and precomputed intermediate results (< 50 MB total) so users can skip multi-hour cluster inference and directly reproduce downstream analyses and plots.
- `outputs/`: Generated publication-ready PDF and PNG figures.

## Execution Modes

Every notebook exposes two top-level switches:
- `RUN_INFERENCE = False` (default): Skips model inference and loads the precomputed intermediate results from `data/` to run downstream analyses and reproduce the figure immediately.
- `RUN_FULL_INFERENCE = False` (default): When `RUN_INFERENCE = True`, runs a fast subset demonstration by default. Set `RUN_FULL_INFERENCE = True` to run full-scale inference (**requires a GPU and may take a long time**).

## Directory Overview

| Folder | Notebook | Description |
| :--- | :--- | :--- |
| `Fig2b/` | `Fig2b_scaling_law.ipynb` | Scaling law in TF number (with vs. without self-distillation) using 43-TF checkpoints in `checkpoints/Fig2b-related-checkpoints/`. |
| `Fig2e/` | `Fig2e_external_benchmarks.ipynb` | External experimental assay benchmarks (TF mutation, DNA mutation, HITS-FLIP, PADIT-seq/MITOMI, HT-SELEX, SNP-SELEX) using `checkpoints/seq2kd.pt`. |
| `Fig3/` | `Fig3_motif_enrichment_and_jsd.ipynb` | De novo motif discovery (`NRF1` 20k DNA demo + `STREME`) and direct on-the-fly computation of 5-bp min-match JSD vs. JASPAR2024 (644 TFs) from predicted PWMs. |
| `Fig4/` | `Fig4_eqtl_and_go_enrichment.ipynb` | Per-TF eQTL Δaffinity inference demo, on-the-fly linear regression (`ETV2`/`SNAI1`), and GO enrichment (Fig 4A/B). |
| `Fig5/` | `Fig5_clinvar_and_case_studies.ipynb` | ClinVar coding/promoter pathogenicity analysis (Fig 5A) and `TERT:c.-124C>T` / `F7:c.-61G>T` case studies with live single-variant all-TF scoring helper (Fig 5B). |
