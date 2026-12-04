# Seq2Kd: Protein-DNA Binding Affinity Prediction

Seq2Kd is a deep learning model for predicting protein-DNA binding affinities ($pK_d$) using cross-attention mechanisms between protein and DNA sequence representations. The model leverages high-dimensional embeddings from the ESM2 protein language model to achieve high-precision affinity estimation directly from sequences, with optional prediction uncertainty estimation (`pError`).

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Basic Inference](#basic-inference)
  - [Optional pError Uncertainty Head](#optional-perror-uncertainty-head)
- [Input & Output Format](#input--output-format)
- [Model Checkpoints](#model-checkpoints)
- [Reproducibility Notebooks](#reproducibility-notebooks)
- [Configuration](#configuration)
- [Dependencies](#dependencies)
- [License](#license)

## Features

- **Affinity Prediction**: Predicts protein-DNA binding affinities ($pK_d$) and binding probability directly from sequences.
- **ESM2 Integration**: Uses `esm2_t33_650M_UR50D` protein language model embeddings.
- **Cross-Attention Mechanism**: Models protein-DNA interactions through bidirectional cross-attention layers.
- **Uncertainty Estimation (`pError`)**: Automatically loads the optional `pError` head (`checkpoints/perror-head/perror_head.pt`) when available to output per-prediction error estimates.

## Installation

### 1. Clone the repository

This repository uses [Git LFS](https://git-lfs.com/) to store model checkpoints (`.pt` files). Make sure Git LFS is installed before cloning:

```bash
git lfs install
git clone https://github.com/luojunchen/Seq2Kd.git
cd Seq2Kd
```

### 2. Create conda environment

**Option A: Using `environment.yml` (Recommended)**

```bash
conda env create -f environment.yml
conda activate seq2kd
```

**Option B: Manual installation**

```bash
conda create -n seq2kd python=3.10
conda activate seq2kd

# Install PyTorch (CUDA 12.4)
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124

# Install ESM2 and core dependencies
pip install fair-esm==2.0.0 numpy==1.26.4 pandas==2.2.3 scipy==1.14.0 click==8.0.4 tqdm==4.66.5 ruamel.yaml==0.16.12 matplotlib==3.9.2 jupyter ipykernel
```

### 3. ESM2 model weights

The ESM2 model weights (`esm2_t33_650M_UR50D.pt`, ~2.5 GB) are automatically downloaded on first use. Alternatively, you can pre-download them into `checkpoints/esm/`:

```bash
mkdir -p checkpoints/esm
cd checkpoints/esm
wget https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt
```

## Project Structure

```
Seq2Kd/
├── cfg/                                       # Model configuration files
│   └── cfg01.yaml
├── checkpoints/                               # Model checkpoints (Git LFS)
│   ├── esm/                                   # ESM2 weights (auto-downloaded)
│   ├── seq2kd.pt                              # Main Seq2Kd checkpoint
│   ├── perror-head/
│   │   └── perror_head.pt                     # Optional pError uncertainty head
│   └── Fig2b-related-checkpoints/             # 43-TF checkpoints for Figure 2B scaling law
│       ├── 43TF-finetune-with-distillation.pt
│       └── 43TF-finetune-without-distillation.pt
├── data/                                      # Mutation benchmark datasets
│   ├── DNA_mutation_dataset.txt
│   └── TF_mutation_dataset.txt
├── examples/                                  # Example input and output files
│   ├── example_input.txt
│   └── example_output.csv
├── notebooks/                                 # Reproducibility notebooks (Figures 2B, 2E, 3, 4, 5)
│   ├── Fig2b/
│   ├── Fig2e/
│   ├── Fig3/
│   ├── Fig4/
│   ├── Fig5/
│   └── README.md
├── src/
│   ├── inference.py                           # Main inference CLI
│   └── models/
│       ├── seq2kd.py                          # Main Seq2Kd model
│       ├── esm_embedding.py                   # ESM2 embedding wrapper
│       ├── datasets.py                        # Dataset classes
│       ├── data_utils.py                      # Data utilities
│       └── common.py                          # Common utilities
├── run.sh                                     # Convenience script for standard inference
├── environment.yml                            # Conda environment specification
└── README.md
```

## Usage

### Basic Inference

```bash
python src/inference.py \
  --model-path ./checkpoints/seq2kd.pt \
  --config-path ./cfg/cfg01.yaml \
  --input-path ./examples/example_input.txt \
  --output-dir ./examples
```

Or run the provided script:

```bash
bash run.sh
```

### Optional `pError` Uncertainty Head

By default, `src/inference.py` automatically checks for `checkpoints/perror-head/perror_head.pt` relative to `--model-path` (or the repository root).
- If found, an additional `perror` column is included in the output CSV.
- If not found, inference runs normally without the `perror` column.
- You can also specify a custom path explicitly via `--perror-head-path /path/to/perror_head.pt`.

## Input & Output Format

### Input Format

Plain text file with space-separated DNA and protein sequences (one pair per line):

```
ATCGATCG... MKTVRQERLK...
GCTAGCTA... MPPEPTIDE...
```

### Output Format

Inference writes a CSV file (`<input_stem>_output.csv`, see `examples/example_output.csv`) with the following columns:

| Column | Description |
|--------|-------------|
| `protein_sequence` | Input protein amino acid sequence |
| `dna_sequence` | Input DNA sequence |
| `predicted_pKd` | Predicted binding affinity ($pK_d$) |
| `predicted_class` | Binary binding class (`0` = non-binding, `1` = binding) |
| `prob_class_neg` | Predicted probability of non-binding (`class 0`) |
| `prob_class_pos` | Predicted probability of binding (`class 1`) |
| `perror` *(optional)* | Predicted uncertainty / error estimate (included when `perror_head.pt` is present) |

## Model Checkpoints

| Checkpoint | Description |
|------------|-------------|
| `checkpoints/seq2kd.pt` | Main Seq2Kd model trained through three stages: pre-training, fine-tuning on ivtFOODIE binding affinity data, and self-distillation |
| `checkpoints/perror-head/perror_head.pt` | Optional pError head for uncertainty estimation |
| `checkpoints/Fig2b-related-checkpoints/43TF-finetune-with-distillation.pt` | Pre-trained and 43-TF fine-tuned Seq2Kd model with self-distillation (Figure 2B) |
| `checkpoints/Fig2b-related-checkpoints/43TF-finetune-without-distillation.pt` | Pre-trained and 43-TF fine-tuned Seq2Kd model without self-distillation (Figure 2B) |

## Reproducibility Notebooks

See [notebooks/README.md](notebooks/README.md) for self-contained Jupyter notebooks, lightweight inputs, and precomputed intermediate results reproducing Figures 2B, 2E, 3, 4A/B, and 5A/B.

## Configuration

Configuration files are located in `cfg/cfg01.yaml`. Key parameters:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `d_model` | Hidden dimension size | 512 |
| `num_cross` | Number of cross-attention layers | 12 |
| `use_protein_len` | Maximum protein sequence length | 512 |
| `dna_len` | Maximum DNA sequence length | 41 |
| `esm_path` | Path to ESM2 checkpoints | `./checkpoints/esm` |

## Dependencies

Core packages (defined in `environment.yml`):

| Package | Version | Description |
|---------|---------|-------------|
| Python | 3.10 | Programming language |
| PyTorch | 2.4.0 | Deep learning framework (CUDA 12.4) |
| fair-esm | 2.0.0 | ESM2 protein language model |
| numpy | 1.26.4 | Numerical computing |
| pandas | 2.2.3 | Data manipulation |
| scipy | 1.14.0 | Scientific computing |
| click | 8.0.4 | Command-line interface |
| tqdm | 4.66.5 | Progress bars |
| ruamel.yaml | 0.16.12 | YAML parsing |
| matplotlib | 3.9.2 | Visualization |
| jupyter / ipykernel | latest | Reproducibility notebooks |

## License

This project is licensed under the MIT License.

## Acknowledgments

- [ESM](https://github.com/facebookresearch/esm) — Protein language models from Meta AI / FAIR
