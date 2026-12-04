# Seq2Kd Reproducibility Notebooks

This directory contains self-contained Jupyter notebooks for reproducing the main figures of the Seq2Kd manuscript. Each figure folder includes:

- `*.ipynb`: Executed notebook with both model inference code and figure plotting code.
- `data/`: Lightweight inputs and precomputed intermediate results (< 50 MB total) so users can skip time-consuming inference steps and directly reproduce downstream analyses and plots.
- `outputs/`: Generated publication-ready PDF and PNG figures.

## Execution Modes

Every notebook exposes two top-level switches:
- `RUN_INFERENCE = False` (default): Skips model inference and loads the precomputed intermediate results from `data/` to reproduce the figure immediately.
- `RUN_FULL_INFERENCE = False` (default): When `RUN_INFERENCE = True`, runs a fast subset demonstration by default. Set `RUN_FULL_INFERENCE = True` to run full-scale inference (**requires a GPU and may take a long time**).

## Directory Overview

| Folder | Notebook | Description |
| :--- | :--- | :--- |
| `Fig2b/` | `Fig2b_scaling_law.ipynb` | Scaling law in TF number (with vs. without self-distillation) using 43-TF checkpoints in `checkpoints/Fig2b-related-checkpoints/`. |
| `Fig2e/` | `Fig2e_external_benchmarks.ipynb` | External experimental assay benchmarks (TF mutation, DNA mutation, HITS-FLIP, PADIT-seq/MITOMI, HT-SELEX, SNP-SELEX) using `checkpoints/seq2kd.pt`. |
| `Fig3/` | `Fig3_motif_enrichment_and_jsd.ipynb` | De novo motif discovery (`NRF1` demo) and global 5-bp min-match JSD distribution vs. JASPAR2024 (with all human TF predicted PWMs). |
| `Fig4/` | `Fig4_eqtl_and_go_enrichment.ipynb` | Per-TF eQTL Δaffinity association (Fig 4A) and GO enrichment (Fig 4B). |
| `Fig5/` | `Fig5_clinvar_and_case_studies.ipynb` | ClinVar coding/promoter pathogenicity analysis (Fig 5A) and TERT-GABPA / HNF4A case studies (Fig 5B). |
