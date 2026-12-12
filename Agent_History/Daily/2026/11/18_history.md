# 2026-11-18

## Task

Implement the four follow-ups approved after the 91.15% investigation (see
`sessions/2026-11-15_训练成功达91.1%验证准确率/investigation_report.md` §8.5):

1. save and evaluate both the live and the EMA weights every epoch;
2. add a genuinely held-out test split and multi-seed support;
3. deduplicate the dataset before splitting;
4. write the 250-epoch experiment command into the documentation.

## Findings

- The logged validation metric is EMA-weight accuracy. Live weights were never
  saved or evaluated, so the live-vs-EMA gap cannot be measured post hoc from
  the existing `runs/` artifacts.
- The reported 91.15% is best-of-250 on the same 6,845 validation images used
  for hyperparameter/best-epoch selection, with a single seed and no held-out
  test set.
- The dataset contained 140 duplicate groups / 143 redundant copies, including
  49 validation images byte-identical to a training image (+0.05pp exact-leak
  inflation).
- The historical validation indices can be preserved bit-for-bit when
  `--test-split 0` if the test split is carved out of the training side after
  the legacy validation allocation. This keeps old/new validation numbers
  comparable while adding a held-out test set.
- A multi-seed run can reuse one warm-up checkpoint. A per-seed warm-up needs a
  separate step-1 run with `--maol-force-warmup` (documented limitation).

## Changes

- `data/nested.py`: `_file_digest` (BLAKE2b-128), `deduplicate_dataset`,
  `stratified_three_way_split`; `__all__` updated.
- `backends/torch/train_backend.py`: new flags `--dedupe`, `--test-split`,
  `--paired-eval`, `--live-checkpoint`, `--seed-list`; paired live/EMA
  evaluation with a separate best-live checkpoint; `test_metrics.json`
  (accuracy, macro accuracy, per-class accuracy, confusion matrix);
  `dedupe_report.json`; held-out test loader; multi-seed aggregate JSON;
  `main` split into `_build_parser` / `_execute` / seed loop.
- `tests/test_paired_eval_splits.py` (new): dedupe, three-way split legacy
  equivalence, CLI defaults/validation, live checkpoint resolution, selection
  helper and seed aggregation.
- `best_train_commands.txt`: rewritten with the 250-epoch long-run command, the
  historical 91.15% reproduction command (step 4b), aligned warm-up/probe/CE
  flags, output-file documentation and Windows equivalents.
- `README.md`: 250-epoch command, new flags/fields, paired-evaluation and
  provenance/seed policy notes.
- `sessions/2026-11-15_训练成功达91.1%验证准确率/smoke_stage_b.py`: synthetic
  end-to-end smoke; `investigation_report.md` §9 implementation log appended.

## Validation

- Full test suite: `62 passed` (`MPLBACKEND=Agg`), up from 49.
- Synthetic end-to-end smoke (`SMOKE PASS`, CPU, 6 classes × 12 images with two
  artificial duplicates): dedupe 74→72 (one conflicting-label group);
  48/12/12 train/val/test; MAOL 3 epochs with paired eval produced a live
  checkpoint plus test metrics (EMA 66.67% / live 50.00% on 12 test images);
  multi-seed aggregate count=2; CE control produced ema/live test artifacts.
- Not run locally: full `Dataset/` 250-epoch training (DGX, ~10 h/seed).

## Pending

- Run the 250-epoch × 3-seed protocol on the DGX with aligned steps 1/2/4 and
  report `test_metrics.json` plus the aggregate mean/std.
- Optional: per-seed warm-up (`--maol-force-warmup`) for a fully independent
  multi-seed estimate.
- Do not compare new dedupe/test-split runs numerically with historical runs;
  the split and dataset changed.

## Update 2026-12-11 (post-implementation independent audit)

Two independent auditors re-checked the four follow-ups (dedupe/three-way
split, paired live/EMA evaluation and saving, multi-seed aggregation, docs).

- Verdicts: dedupe/split/test isolation PASS; paired eval/save PASS; multi-seed
  PASS; documented 250-epoch command PASS (parser-level). No full `Dataset/`
  training was run.
- Demo conflicts found and fixed: live checkpoint selection now follows
  `--early-stop-metric` like the EMA model (previously hardcoded val_acc);
  test evaluation now ignores stale checkpoints left by earlier runs; multi-seed
  runs write `<stem>_seed<seed><suffix>` checkpoints so seeds no longer
  overwrite each other; duplicate seeds are rejected; a class erased by dedupe
  now aborts with a clear error instead of writing NaN metrics.
- Docs fixed: runbook step 4b adds explicit `--no-paired-eval`; README command
  gains `--warmup-epochs 5`; `test_metrics.json` is documented as “not written
  when the split is empty”; paired-eval wording now says the live checkpoint is
  saved when it improves; stale `--init-from` references removed; multi-seed
  checkpoint naming documented.
- Validation: `66 passed in 3.46s`; synthetic end-to-end smoke `SMOKE PASS`
  (dedupe 74→72, 48/12/12, paired live/EMA checkpoints + test metrics,
  2-seed aggregate); all runbook/README commands parse with the real parser.
- Residual: MAOL multi-seed not run end-to-end on real data; the 250-epoch
  × 3-seed protocol still has to run on the DGX; `--val-split 0` fallback edge
  (live weights written to the EMA checkpoint path) remains and is documented
  here as a known edge, not exercised by the documented commands.
