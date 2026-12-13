# Nix Vision Pro — MAOL and CE Control

CNN-only image classification implementing **MAOL (Multi-Attractor Optimized
Learning)**.  The active theory is `MAOL.docx`; the old MAOIDL Omega/IDSI system,
the token transformer, and the NumPy backend were removed.

## What MAOL is

Each class is a leaf **well**: a center `c` and radius `r` in the 256-d embedding
space.  Wells are nested in a tree defined by the dataset directory hierarchy.
Only leaf centers/radii are learnable; parent centers/radii are derived bottom-up
from child centers and subtree training counts.

Classification in MAOL mode uses a prototype head, not a linear classifier:

```text
logits_c = -||h - c_c||^2 / tau
```

`h = L2Normalize(ReLU(fc1(flatten(features))))`; the prototype head and all five
geometry losses share this unit-sphere representation.  No additional module is
inserted into the backbone.

`--maol-mode none` is the **CE linear control**: it uses the same CNN backbone,
raw `ReLU(fc1(...))`, a plain `Linear(256, num_classes)` head, and CE only.  It
does not build wells, radii, `c_EMA`, or `tau`, and it skips MAOL warm-up/probe.

The six losses are:

```text
L_MAOL = L_CE
       + lambda_1 * L_intra
       + lambda_2 * L_sep
       + lambda_3 * L_nest
       + lambda_4 * L_cov
       + lambda_5 * L_center
```

All terms use the effective-count denominators from the updated document:
`L_CE`/`L_intra` over batch size, `L_sep` over valid sibling pairs, `L_cov`/
`L_center` over present leaf classes, `L_nest` over non-root nodes.

During warm-up, leaf centers are recomputed at the start of each epoch from the
current backbone and kept frozen (`requires_grad=False`); only `L_CE` is used.
For the first 100 warm-up iterations `tau=1.0`; afterwards
`tau_warm = mean ||h_i - c_yi||^2`.  At the end of warm-up the document's
statistics (`c_EMA`, `q`, `d_intra`, `d_inter`, confusion weights, margins,
`tau0 = d_intra^2`) are initialized and the wells are unfrozen.

## Dataset layout

The tree is encoded by directories.  A leaf is a directory containing images and
no child class directories:

```text
Dataset/
  living-matters/
    animals/
      cat/
      dog/
      ...
    plants/
      daisy/
      ...
  non-living-matters/
    artificial/
      airplane/
      ...
    natural/
      mountain/
      ...
```

Leaf directory names are the class labels and must be unique.  A directory may
not contain both images and nested class directories.

The current dataset has 18 leaf classes and 34,233 images.

## Architecture

- Five stages: `Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> SE -> MaxPool`
- Width scale over `(32, 64, 128, 256, 256)`; default `1.5`
- `h = L2Normalize(ReLU(fc1(flatten(features))))`, unit norm; the classifier and all geometry losses use this same normalized `h`
- `PrototypeHead` with 18 leaf wells (current dataset)
- Input `224 x 224`, total stride `/32`

## Install

```powershell
python -m venv --system-site-packages venv313
.\venv313\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On the DGX Spark (Linux), create a Linux venv instead; the Windows `venv313`
binaries are not usable there:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python 3.13 is the tested runtime.  Training was validated on the DGX Spark via
Syncthing and locally on CPU for smoke tests.

## Training workflow

### 1. Warm-up only

Warm-up must be at least 5 epochs; the default is 15 because MAOL warm-up does
**not** start from a pretrained backbone.  It uses clean images by
default (RandAugment is off), recomputes leaf centers at every epoch, and freezes
them.  `tau` is fixed at `1.0` for the first 100 iterations; afterwards the
measured `tau_warm` is used.  If `tau_warm < --maol-tau-floor` (default `1e-2`),
the code falls back to `tau=1.0` instead of using a collapsed value.

Warm-up LR defaults to `2 * lr[0]`; override with `--maol-warmup-lr`.

```powershell
python train.py `
  --data-dir Dataset `
  --device cuda `
  --batch-size 128 `
  --num-workers 8 `
  --seed 42 `
  --dedupe `
  --test-split 0.1 `
  --model-width-scale 1.5 `
  --maol-warmup-epochs 15 `
  --maol-warmup-only `
  --checkpoint checkpoints/maol_model.pt `
  --maol-warmup-ckpt checkpoints/maol_warmup.pt `
  --json-dir runs `
  --no-early-stop
```

`--dedupe` and `--test-split` must match the probe and full-training commands
below.  Dedupe removes byte-identical duplicate images before splitting, and the
test split is reserved out of the training side, so warm-up never sees test
images.  Runs that enable these flags are not numerically comparable with the
historical 120/150/250-epoch runs.

At the end, the sanity gate checks:

```text
val_acc >= 2 / num_classes
d_inter / d_intra >= 1.3
q_max / q_median <= 10
tau_floor <= tau0 <= 10
```

If any check fails, the run writes `warmup_diagnostics.json` and
`warmup_rejected.json`, prints the failures, and exits with code `2`.  No valid
`maol_warmup.pt` is saved; fix the epoch count, LR, or feature scale and rerun.
Use `--no-maol-warmup-sanity` only for debugging.

### 2. Scale probe

The probe starts from the warm-up checkpoint and runs exactly 100 steps.  By
default it is **measurement-only** (`--maol-probe-no-update`): it never calls
`optimizer.step()`, so it cannot damage the warm-up state.  Use
`--maol-probe-update` to run a clipped 100-step trajectory instead.

```powershell
python train.py `
  --data-dir Dataset `
  --device cuda `
  --batch-size 128 `
  --num-workers 8 `
  --seed 42 `
  --dedupe `
  --test-split 0.1 `
  --maol-probe-only `
  --maol-probe-steps 100 `
  --maol-probe-no-update `
  --maol-warmup-ckpt checkpoints/maol_warmup.pt `
  --checkpoint checkpoints/maol_model.pt `
  --json-dir runs
```

Outputs:

- `probe_metrics.jsonl`: per-step `loss`, `grad_h`, `grad_param`,
  `total_grad_norm` (pre-clip), `total_grad_norm_postclip`, `tau`, `lr`
- `probe_summary.json`: mean/median/p90/min/max for each metric; per-term
  gradients for `backbone`, `fc1`, `centers`, `radii`

`grad_h` is the gradient norm w.r.t. the shared embedding `h`.  `L_nest`,
`L_cov`, `L_center` have zero `grad_h` by construction; inspect their
`grad_param` (centers/radii) and loss instead.

Lambda guidance:

- If a term's `grad_h` is more than 10x `CE`, lower its lambda to `0.1` or
  `0.01`.
- If a term's `grad_h` is more than 100x smaller than `CE`, raise its lambda to
  `2-5`.
- Target: all six terms within roughly one order of magnitude.
- `L_sep` is noisy early; starting at `0.1` is reasonable.
- `L_cov` and `L_center` are stability terms; keep them in `0.1-1.0`.

### 3. Full MAOL training (250-epoch long run)

`--epochs 250` is the length of the current best-MAOL run (91.15% validation,
2026-11-15).  Selection and early stopping still use `val_acc` on the EMA
weights; the 2026-11-18 flags below add honest measurement rather than a new
selection rule: `--dedupe` removes byte-identical duplicates before splitting,
`--test-split 0.1` reserves a held-out test split (evaluated once after
training; the test file is written only when the split is non-empty),
`--paired-eval` evaluates the live weights on the same validation split every
epoch and saves their best checkpoint.  This command runs one seed; a
multi-seed mean±std estimate is research-only (3x cost, add
`--seed-list 42 43 44`; per-seed checkpoints get a `_seed<seed>` suffix and an
aggregate JSON is written).

```powershell
python train.py `
  --data-dir Dataset `
  --device cuda `
  --epochs 250 `
  --batch-size 128 `
  --num-workers 8 `
  --warmup-epochs 5 `
  --seed 42 `
  --dedupe `
  --test-split 0.1 `
  --model-width-scale 1.5 `
  --maol-mode full `
  --ema 0.9999 `
  --paired-eval `
  --live-checkpoint checkpoints/maol_live_model.pt `
  --maol-warmup-ckpt checkpoints/maol_warmup.pt `
  --maol-lambda-intra 1.0 `
  --maol-lambda-sep 2.0 `
  --maol-lambda-nest 1.0 `
  --maol-lambda-cov 0.5 `
  --maol-lambda-center 0.5 `
  --checkpoint checkpoints/maol_model.pt `
  --json-dir runs `
  --plot-real-time
```

A run now writes `test_metrics.json` (held-out test accuracy for the EMA and
live checkpoints, per-class accuracy, confusion matrix), `dedupe_report.json`,
and a `summary.json` with `best_epoch_live`, `best_val_acc_live`, `test_metrics`,
and `seed`; epoch rows gain `val_live_acc`, `val_live_loss_total`,
`val_live_loss_ce`, and `improved_live`.  Multi-seed runs also write
`runs/aggregate-<timestamp>-seedlist.json` with mean/std across seeds.

The historical protocol behind 91.15% (the same validation images also selected
the best epoch; no dedupe and no held-out test) is the same command with
`--epochs 250`, `--no-paired-eval` (paired evaluation defaults on when EMA is
enabled), and **without** `--dedupe --test-split --live-checkpoint
--seed-list`; see `best_train_commands.txt` step 4b.  Never compare numbers
across the two protocols.

If `--maol-warmup-ckpt` exists, full training loads it, runs the same sanity
gate on the validation split, and skips warm-up.  A failed gate exits with code
`2` before any training step.  Use `--maol-force-warmup` to regenerate the
checkpoint.  Without the flag, a missing warm-up checkpoint is created
automatically and must pass the same gate before training starts.

### 4. CE linear control (no MAOL)

`--maol-mode none` is the no-MAOL control: raw `fc1+ReLU`, `Linear(256, N)`, CE
only, no warm-up, no probe, no wells.  Use the same epochs/LR/augmentation/EMA
and the same `--dedupe`/`--test-split` flags as the MAOL run you are comparing
against.

The current dataset has 18 leaf classes, so both MAOL and this control run
18-class.  The historical 93.6% MAOIDL model used **12 classes** and a
token-transformer head; it is not a direct comparison with the current runs.

```powershell
python train.py `
  --data-dir Dataset `
  --device cuda `
  --epochs 250 `
  --batch-size 128 `
  --num-workers 8 `
  --seed 42 `
  --dedupe `
  --test-split 0.1 `
  --amp-mode auto `
  --optimizer adamw `
  --lr 0.0002 `
  --lr-schedule cosine `
  --min-lr-ratio 0.05 `
  --warmup-epochs 5 `
  --weight-decay 1e-4 `
  --grad-clip 1.0 `
  --augment `
  --rotation 20 `
  --brightness 0.25 `
  --contrast 0.25 `
  --saturation 0.25 `
  --model-width-scale 1.5 `
  --maol-mode none `
  --ema 0.9999 `
  --paired-eval `
  --live-checkpoint checkpoints/ce_live_model.pt `
  --early-stop `
  --early-stop-metric val_acc `
  --patience 50 `
  --min-delta 0.000001 `
  --checkpoint checkpoints/ce_model.pt `
  --json-dir runs `
  --plot-real-time
```

The run directory is named `...-ce-seed_42`; checkpoints record
`head_type=linear`, `embedding_norm=raw`, and `maol=false`.  Like the MAOL run,
the CE control writes `test_metrics.json` and, with `--paired-eval`, a best-live
checkpoint (`checkpoints/ce_live_model.pt`).  `predict.py` accepts both MAOL and
CE checkpoints; the GUI remains MAOL-only.

## Inference

```powershell
python predict.py Dataset/living-matters/animals/cat/0001.jpg `
  --weights checkpoints/maol_model.pt --probabilities --top-k 3 --device cuda
```

`predict.py` accepts both MAOL prototype checkpoints (`embedding_norm=l2`) and
CE linear checkpoints (`head_type=linear`, `embedding_norm=raw`, `maol=false`).
Old MAOIDL token/linear checkpoints and old raw-scale MAOL checkpoints fail with
a clear message; the old architectures are not part of this build.

## GUI

```powershell
python gui.py --checkpoint checkpoints/maol_model.pt
```

The GUI is a "MAOL field station": open a checkpoint, then open an image or
camera.  It shows the nearest leaf well, confidence, top-5 probability bars, tree
size, `tau`, and checkpoint metadata.  It does **not** load old MAOIDL models.

## Metrics and plotting

Each run writes:

```text
runs/<timestamp>-maol-seed_42/   # MAOL
runs/<timestamp>-ce-seed_42/     # CE linear control
  config.json
  warmup_metrics.jsonl      # MAOL only
  warmup_stats.json         # MAOL only
  epoch_metrics.jsonl
  summary.json
  test_metrics.json         # held-out test split (written only when --test-split > 0)
  dedupe_report.json        # when --dedupe was used
runs/aggregate-<timestamp>-seedlist.json   # when --seed-list was used
```

With `--seed-list`, per-seed runs write `<checkpoint stem>_seed<seed><suffix>`
(e.g. `checkpoints/maol_model_seed43.pt`); an explicit `--live-checkpoint`
gets the same treatment (e.g. `checkpoints/maol_live_model_seed43.pt`).
`test_metrics.json` evaluates only checkpoints written by the current run
(stale files from an earlier run are skipped).

Per epoch the trainer logs train/val total, CE, intra, sep, nest, cov, center,
accuracy, gap, gradient norm, hidden norm, `tau`, `d_intra`, `d_inter`,
`margin_cap`, mean leaf radius, mean leaf center norm, and the five lambdas.
With `--paired-eval` and EMA enabled, each row also logs `val_live_acc`,
`val_live_loss_total`, `val_live_loss_ce`, and `improved_live`.
`mean_leaf_center_norm` is the norm of the raw `head.centers` parameter (the head
classifies with internally normalized centers, so the reported value is slightly
below 1); `d_intra`, `d_inter` and `margin_cap` are warm-up-derived constants and
therefore identical in every row by design.
The CE control logs zero for the well/geometry fields and no `warmup_*` files.

`summary.json` contains `best_val_acc` / `best_epoch` (EMA selection model),
`best_val_acc_live` / `best_epoch_live` (paired live model), `test_metrics` with
per-checkpoint `acc`, `macro_acc`, `per_class_acc`, and `confusion_matrix`, and
the `seed` used.  Only `test_metrics` is a held-out number; `best_val_acc`
selected the checkpoint and is therefore optimistically biased.

Plotting is owned by the trainer:

```powershell
python train.py ... --plot-once        # save the plot and open a window after training
python train.py ... --plot-real-time   # update a live window during training
```

Both flags always write `runs/<run>/epoch_metrics_plot.<ext>` (format via
`--plot-output-format`, default `png`; directory via `--plot-output-dir`). A GUI
window opens only when the active matplotlib backend supports one:

- Interactive backends (`qtagg`, `tkagg`, `gtk3agg`, ...) open a window.
- Headless backends (`agg`, `pdf`, `svg`, ...) cannot show a window; the trainer
  prints a warning and still saves the final image. This is the normal case on
  the DGX Spark or any SSH/batch run (the runbook sets `MPLBACKEND=Agg`), so copy
  the PNG back instead of expecting a window.
- GUI backend names also end in `agg`; interactivity is detected from the exact
  backend name, not a substring test (older code misclassified `qtagg`/`tkagg`
  as headless and silently disabled both the window and drawing updates).

`plot.py` can also be run directly to pick an existing JSONL file.

## Training policy notes

- MixUp, CutMix, focal loss, and label smoothing are removed.
- RandAugment remains; validation is always clean.
- EMA is optional and **off by default**.  `--ema` enables it with
  `--ema-decay` (default `0.9993`; the documented training commands set
  `--ema 0.9999`, the decay chosen after the `0.9993` experiment); `--ema 0.999`
  sets the decay directly;
  `--no-ema` disables it.  Parameters **and floating buffers** (BatchNorm
  `running_mean`/`running_var`) are averaged with the same decay, so the
  evaluated EMA model always uses statistics that belong to its own lagged
  weights.  Integer counters (`num_batches_tracked`) and MAOL statistic buffers
  (`c_EMA`, `q`, `tau`, margins) are copied exactly.  Do not copy live
  BatchNorm statistics into a lagged EMA model: measured on this project, a
  one-epoch statistics/weights mismatch drops validation accuracy from 73.5%
  to 63.9%, and a 112-epoch mismatch drops it to 4.2%.  Use the same EMA
  setting for MAOL and CE controls.
- Paired evaluation (`--paired-eval`, default on when EMA is enabled) logs both
  weight views: EMA remains the selection/early-stopping model, while the live
  model is evaluated on the same validation split every epoch and its best
  checkpoint is saved separately when it improves (default path
  `checkpoints/*_live.pt`).  This makes the live-vs-EMA gap measurable instead of
  inferred; the reported 91.15% is an EMA-number and is not directly comparable
  to a live number.
- `--test-split 0.1` reserves a held-out test split that is never used for
  training, selection, or early stopping; it is evaluated once after training
  into `test_metrics.json` (not written when the split is empty).  Tuning
  against it would make it a validation set again, so treat it as read-once.
- `--dedupe` hashes every image (BLAKE2b-128) and removes byte-identical copies
  before splitting, so duplicates cannot leak across train/val/test; the report
  lands in `dedupe_report.json`.  The historical runs predate this and contained
  49 validation images byte-identical to training images (+0.05pp).  Hashing the
  full 34,233-image dataset costs about 3 minutes per run and repeats for every
  seed in a `--seed-list` run.
- `--seed-list 42 43 44` repeats the whole job once per seed and writes
  `runs/aggregate-<timestamp>-seedlist.json` with mean/std per metric; per-seed
  checkpoints get a `_seed<seed>` suffix.  A single seed cannot support a
  significance claim.
- Class weighting is optional and **off by default** (standard CE).
- Temporary backbone freeze is optional and **off by default**.
- AMP is supported with `--amp-mode {auto,on,off}`.
- Checkpoints are loaded with `weights_only=True`; load only trusted files.
- Warm-up and probe do **not** start from a pretrained checkpoint; MAOL starts
  from the current backbone and forms the unit-sphere geometry itself.

## Tests

```powershell
$env:MPLBACKEND = "Agg"
.\venv313\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

The 2026-11-18 additions are covered at unit/helper level by
`tests/test_paired_eval_splits.py` (dedupe, three-way split, CLI validation,
paired-eval helpers, seed aggregation).  The end-to-end wiring (dedupe before
split, test images never touched before the final evaluation, `test_metrics.json`
contents) is exercised by the synthetic smoke script rather than by pytest; a
full-Dataset long run is still the remaining validation step.
