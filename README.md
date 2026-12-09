# LA-DF V2

Author: **Shen Jiayu**. Code license: **MIT**. Prepared for the private repository `ouiyu/Ginko-ase-selection`.

Bounded length-aware dual-modal fusion for neuroprotective peptides of 2–15 standard amino acids. Frozen ProtT5-XL representations (1024 dimensions) feed an NP classification network. The chemical branch uses radius-2 and radius-3 Morgan count fingerprints (2048 dimensions each), eight physicochemical descriptors, and LightGBM. Chemical fusion weights are bounded to 0.1–0.9 in the 2–4, 5–8 and 9–15 aa bands.

The modeling pool contains 1360 sequences (726 positive, 634 negative). The main evaluation comprises 730 fixed matched members (365/365) of the same modeling pool. It uses strict outer-fold OOF predictions, training-side inner-OOF length-dependent Logit centering and threshold 0.5. It is an internal evaluation subset, not an independent external test set. The 1360 supplementary evaluation uses raw scores and the original inner-selected thresholds.

| Evaluation | MCC, mean ± sample SD | AUROC | AP |
|---|---:|---:|---:|
| Matched 730, centered | 0.5834 ± 0.0666 | 0.8564 ± 0.0364 | 0.8194 ± 0.0591 |
| Full 1360, raw | 0.7041 ± 0.0692 | 0.9049 ± 0.0282 | 0.8949 ± 0.0472 |

## Layout

| Directory | Contents |
|---|---|
| `src/` | Portable frozen feature and CV inference implementation |
| `configs/` | Frozen V2 feature order, per-fold weights, thresholds and intercepts |
| `data/`, `splits/` | NP1360, fixed NP730 membership, current split and split-system audit |
| `experiments/` | Baseline and ablation source, data, configuration and selected tabular evidence, grouped by original experiment name |
| `results/` | Preserved strict OOF scores and paper summary tables |
| `checkpoints/` | Thirty-weight mapping and external artifact SHA256 manifest; no fitted model binaries |
| `examples/` | Input and preserved output example |
| `docs/` | Provenance, path changes, experiment index, limitations and validation |

The complete 12 GB research archive is maintained separately. Old logs, fitted weights, pretrained binaries, feature arrays, generated search grids, duplicate copies, temporary scripts and early exploratory evidence are excluded from this distribution. Original server files were not deleted. Auxiliary AIP/AOP tables, cleaning and multitask code remain under their experiment directories.

## Installation

The recorded successful inference environment uses Python **3.12.3**, PyTorch **2.12.1+cu130**, Transformers **5.24.1**, RDKit **2026.9.2**, LightGBM **4.7.0**, and scikit-learn **1.6.1**. Requirements pin the core versions; they are an observed environment specification, not proof of a clean install on every platform.

```bash
conda env create -f environment.yml
conda activate ladf-v2
```

The recorded torch build targets CUDA 13.0. A different device build or Python version is a separate environment and requires validation. Historical B4/B5/PLM experiments require additional dependencies; see their source imports and the complete archive. This core environment does not claim to cover all historical training environments.

## Four entry points

Run from the repository root after restoring the artifacts described in [DOWNLOAD_AND_RESTORE.md](DOWNLOAD_AND_RESTORE.md). Evaluation alone needs no weights or feature cache.

```bash
python extract_features.py --input examples/example_input.csv --output runs/example_features.npz --force-fresh-embeddings --device cpu
python reproduce_main.py --mode train --output runs/nested_main --device cpu
python evaluate.py --output runs/evaluation
python predict.py --input examples/example_input.csv --output runs/predictions.csv --score-rule raw_native
```

`reproduce_main.py --mode train` runs the formal NP-only pipeline from the released inputs: frozen feature extraction (or `--feature-cache`), five locked outer folds, three locked inner folds per outer fold, three seeds per branch, bounded fusion/threshold selection using only inner OOF, training-side length Logit intercept fitting, strict outer OOF and both evaluations. It fits 60 neural and 60 chemical models; no 12 GB internal archive is required. This mode is implemented but has not been retrained during packaging. `train.py` remains an explicitly limited single-fold/seed utility. Historical baseline/ablation implementations remain in `experiments/`.

Without retraining, check the inputs and replay final selection/calibration/evaluation:

```bash
python reproduce_main.py --mode check --output runs/protocol_check
python reproduce_main.py --mode replay --output runs/protocol_replay
```

Replay uses released branch probabilities and checks the regenerated fusion weights, thresholds and intercepts against the frozen configuration. It is a selection/evaluation reproduction, not fresh training. Every mode refuses an existing output directory. See [REPRODUCE.md](REPRODUCE.md).

For length-centered predictions, use `--score-rule center05`. For the raw-score threshold-0.5 control, use `--score-rule raw05`. For unseen sequences the encoder is needed; the feature cache is optional. CSV inputs must contain `sequence` (or the column selected by `--sequence-column`), with standard 2–15 aa sequences.

## Final weights and official ProtT5

The separate **`LA_DF_V2_Final_Weights.zip`** contains the actual **`checkpoints/best.pth`** (about 35.3 MB before compression). Extract it beside the source package so the shared `LA-DF-V2/` root merges. It stores the exact original bytes of **15 neural checkpoints and 15 LightGBM models**, the frozen scientific configuration and individual SHA256 values. This is a single-file CV ensemble container. Its name does not indicate new best-epoch selection or a full-data refit. The models were trained for the fixed 25 epochs; no training or weight averaging was performed when creating the bundle.

ProtT5 comes from the official [Rostlab model repository](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc), pinned to revision `94a6abc029ae13029317b140b7424e012bf8dfbf`:

```bash
python download_prott5.py
```

The official binary SHA256 matches the historical encoder. The four official small files were separately downloaded and hash-checked. `configs/prott5_source.json` records the source and fixed revision; `ARTIFACTS.json` contains actual official file URLs. With `best.pth` and official ProtT5, prediction needs **no feature cache and no 12 GB internal archive**.

Our own weight ZIP is supplied with this delivery; its public hosting still awaits upload by the author. No uncreated release URL or DOI is claimed. `checkpoints/BUNDLE_INFO.json` records its SHA256 and `WEIGHT_PROVENANCE.json` records all 30 original source members. `CV_WEIGHT_MAP.csv` retains fold/seed/branch/parameter correspondence. Large binaries remain excluded from the source ZIP and ignored by Git. See [DOWNLOAD_AND_RESTORE.md](DOWNLOAD_AND_RESTORE.md).

## Interpretation and limitations

Inference averages three seed probabilities **within each branch and outer fold**, fuses the two branches using that fold's length weight, optionally centers each fold's fused Logit, then averages five fold scores for ranking and takes a majority vote of five fold decisions for classification. The average score threshold is not substituted for the majority vote. The 30-weight model is a CV ensemble, not a full-1360 refit. Its predictions on training-pool members must never be reported as strict OOF performance.

Historical B1–B9 use `historical_20261204`, while V2 uses `current_V2`; comparisons are descriptive and cannot be treated as paired same-fold significance tests. Current 730-specific retraining and independent external validation have no completed evidence. “方案C” and “AOP软平衡” remain **Unknown / Naming Unresolved**. The original valid experimental results have not been modified.

MIT applies to the author's code. Third-party dependencies, upstream source, pretrained models and source datasets retain their respective licenses and terms. A code license does not relicense those materials. See [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
