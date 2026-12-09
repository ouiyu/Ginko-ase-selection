# Reproduction notes

No training is performed when creating or validating this release. Source results are copied unchanged; recalculations are written separately.

## Environment

Use Python 3.12.3 and the exact core versions in `requirements.txt`. `docs/original_validated_versions.json` records the previous successful validation environment. The server's default environment differs and must not be used as a substitute without testing. The lock covers direct core dependencies, not an exhaustive platform-specific transitive lock. A clean isolated environment installation has not been performed in this release.

## Feature extraction

Use the first README command. The encoder operates in eval mode with bfloat16, amino acids separated by spaces, residue mean pooling excluding EOS, and float32 output. Minor device/batch rounding differences can occur compared with old caches. Use the sequence keys to align feature rows. Chemical features are raw counts plus descriptors in the order in `configs/final_model.json`; do not apply the Joint-network log1p/scaler to LightGBM inputs.

## Unified formal-model reproduction

```bash
python reproduce_main.py --mode check --output runs/check_main
python reproduce_main.py --mode replay --output runs/replay_main
python reproduce_main.py --mode train --output runs/train_main --device cpu
```

The first command checks all locked outer/inner partitions and label/cluster isolation. The second replays all five inner-OOF selections, 729 bounded length-weight combinations per fold, original threshold midpoint search/tie breaks, training-side Logit centering on fixed730 members, strict outer OOF scoring and both evaluations. It asserts agreement of selected alphas, thresholds and 15 intercepts with the published frozen model. It uses released branch probabilities, not the model bundle, and does not train.

The third explicitly trains the formal NP-only model: extract features with official ProtT5 or supply `--feature-cache PATH`; train each of 15 inner and five outer fitting partitions for seeds 42/2025/2026, with one sequence network and one LightGBM per seed; select length fusion/threshold using only inner OOF; fit centering with only inner OOF fixed730 members; evaluate each held-out outer fold. This is 60 neural and 60 chemical fits. Saved outer and inner partitions are released directly in `data/` and `splits/`; the runtime does not import the historical `experiments/` implementations or require internal archive artifacts. Training uses the fixed architecture, 25 epochs, batch64, AdamW, CPU classifier recipe and fixed LightGBM parameters. Auxiliary-task selection and other historical model searches are outside this frozen formal protocol.

No fresh training is executed during packaging. Check/replay and the bundled inference are tested separately; completion of replay is not reported as training reproduction. New training writes only to a new directory and does not replace the supplied `best.pth`. Generated `final_model.json` records new outer-model paths, parameters and calibration; deploying a new run requires explicit integration rather than replacing frozen published parameters silently.

`train.py` is retained as a single-outer-fold, single-seed branch utility. Historical baseline, multitask and ablation source remains under `experiments/` with its original protocol boundaries; the self-contained unified formal-model path is `reproduce_main.py` plus `src/main_protocol.py`.

## Evaluation

`python evaluate.py --output runs/evaluation` reads preserved `V2_scored_oof.csv`, checks the sequence labels and saved outer folds, verifies 730 membership and balance, and recomputes the two primary protocols. It reports five-fold equal-weight means and sample SD (`ddof=1`), including integer lengths and the three primary length bands. Undefined ranking measures use valid folds only; undefined MCC is zero, as in the original tables. Pooled confusion counts are distinct from means of fold metrics.

Use `results/V2_730_metrics_summary.csv` as the preserved original table and `runs/evaluation/metrics_summary.csv` as the new recomputation. Evaluation does not call the full CV ensemble. Avoid labeling new CV-ensemble predictions on any training-pool sequence as OOF.

## Prediction

Extract the final weight ZIP to install `checkpoints/best.pth`, then run `python download_prott5.py` to obtain the official encoder. The bundle preserves all 30 original models and their exact scalers; no training cache is required. Three seeds are averaged before per-fold branch fusion. For `center05`, apply that fold's length intercept to the fused Logit, then threshold at 0.5. For `raw_native`, apply its saved inner-selected raw threshold. Final labels use at least three positive fold votes. Scores are a five-fold average, with no single replacement cutoff. Length-centered adaptation is specific to the matched target distribution and is not established calibration for arbitrary external libraries.

The full archive retains library predictions. New library prediction and new independent external validation have not been performed as part of this release.
