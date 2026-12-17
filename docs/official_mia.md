# MIA bare ConvTrans: training and replay

This is the **bare** side of ten Table 1 comparisons (102 fold/direction
records). Use `gpdnet.train` for GPDNet, not for this control. The adapter
imports the original model and training loop from a user-supplied
[MIA checkout](https://github.com/mchiquier/musclesinaction/tree/acd31dd3302b3c64a2cb19b1dc81143dea606fba).
It does not redistribute upstream code, data or weights.

## Setup

Start in the GPDNet repository with the [MIA data layout](data.md). Obtain a
trusted checkout at `acd31dd3302b3c64a2cb19b1dc81143dea606fba` and set
`MIA` to its root (the parent of the Python package). `--data` and
`--upstream` can point to the same directory. Keep the split files and
`joints2d.npy` alongside the 3D and EMG inputs. The official pipeline reads
the 2D array even though the model uses 3D. Run each invocation in a fresh
process, with one visible NVIDIA GPU except for list preparation.

```bash
python -m pip install -e '.[official]'
export MIA=/path/to/musclesinaction
export CUDA_VISIBLE_DEVICES=0
python -m gpdnet.official_mia --upstream "$MIA" --data data/mia \
  --protocol strict-person --fold Subject0 --task emg2pose \
  --output runs/lists --prepare-only
```

Use a **new** output directory each time. Preparation checks the upstream
[file digests](../gpdnet/official_mia.py) and packaged ordered split
fingerprints, then writes a manifest and local file lists. They contain
dataset identifiers; do not publish run directories. These checks are not
a sandbox for untrusted source. The adapter substitutes a headless logger,
typed YAML overrides, loss-relevant dataset fields and compact checkpoint
retention. It uses the upstream convolution, transformer, loss, optimizer
and training loop. The original loader shuffles training batches and drops
incomplete batches.

## Recipes

| Scope | Conditioning and pose coordinates | Learning rate / workers | Selection |
| --- | --- | --- | --- |
| ID EMG2Pose | Cond, raw | 0.0005 / 2 | Fixed epoch 100, validation on Running |
| ID Pose2EMG | Cond, raw | Upstream release | Replay only, epoch 100 |
| Shared person/exercise EMG2Pose | Cond, raw | 0.0005 / 2 | Fixed epoch 100 |
| Shared person/exercise Pose2EMG | Cond, raw | 0.00005 / 0 | Fixed epoch 100 |
| Strict person/exercise, both tasks | NoCond, root 8 relative | 0.0005 / 2 | Minimum complete source-dev coordinate MSE |

- Locally trained controls: seed 100, batch 64, 101 epochs numbered 0–100,
  AdamW (default weight decay 0.01), no clipping, scheduler multiplier 1,
  coordinate MSE and raw EMG. The strict budget is
  `101 * floor(source_train_windows / 64)` = **17,473–27,068 steps**, not
  the **10,000** used for the corresponding GPDNet predictor. This compares
  historical recipes, not equal budgets or only the effect of one component.
- Cond uses the subject feature `(10 - subject_index) / 10`; NoCond uses 0.1.
  Neither the GPDNet predictor nor its single-modality inference needs a
  subject ID. The ID EMG2Pose trainer uses the original per-exercise training
  order. Shared training excludes the target group but evaluates on that
  group each epoch. Its reported endpoint is fixed, not the native last-batch
  best. Strict folds follow [the source split rule](experiments.md#protocols)
  and select using all source-validation elements, including the final short
  batch, in deterministic order. Strict MIA test scores never select weights.
- ID Pose2EMG uses upstream
  `generalization_new_cond_clean_posetoemg/model_100.pth`
  (SHA-256 `ccc5617769ebd1c9ea8017472cfaa2c4799b1efcc8e1130fd4401e053bf668c5`).
  Its metadata specifies a 25,000-epoch schedule, not that the reported model
  completed it. The original training lists are unavailable here. We check
  the file and **do not claim an exact from-scratch recipe** for this row.

## Commands

```bash
python -m gpdnet.official_mia --upstream "$MIA" --data data/mia \
  --protocol id --task emg2pose --output runs/official/id-e2p
python -m gpdnet.official_mia --upstream "$MIA" --data data/mia \
  --protocol shared-person --fold Subject0 --task pose2emg --output runs/official/person0
python -m gpdnet.official_mia --upstream "$MIA" --data data/mia \
  --protocol strict-exercise --fold ElbowPunch --task emg2pose --output runs/official/elbow
```

Use all [fold names](experiments.md#protocols) and both tasks for the matrix.
Append `--smoke` to a training recipe for one epoch on 128 training and
67 validation windows, without outer scoring. Pass `--checkpoint PATH`
to skip training and score instead. By default only weights-safe loading is
allowed. Legacy pickle checkpoints can execute arbitrary code. Use
`--trusted-legacy` **only** after verifying the source and integrity. For a
trusted copy of the published model:

```bash
python -m gpdnet.official_mia --upstream "$MIA" --data data/mia \
  --protocol id --task pose2emg --output runs/official/id-p2e \
  --checkpoint "$MIA/pretrained-checkpoints/generalization_new_cond_clean_posetoemg/model_100.pth" \
  --trusted-legacy
```

The adapter saves `selected.pth` for training runs. For legacy files without
a fold identifier the caller must verify the original fold. The report
records a checkpoint digest, split digest, epoch, group scores and
`table_field`: read `report[report["table_field"]]` from `metrics.json`.
The manifest's archived reference is for comparison only, never selection.

## Two scoring paths

**Full evaluation** uses evaluation mode, batch 32, original test-list order,
no shuffling or tail dropping. ID averages 15 exercise errors equally; OOD
averages fold errors equally. EMG2Pose uses Euclidean joint distances in mm,
centering both prediction and target for ID/shared, retaining the stored
prediction against centered ground truth for strict. Pose2EMG uses global
raw RMSE within each group.

**Shared-person Pose2EMG only** also calls the upstream
`inference_scripts/inference_id_transf_cond_exercises_posetoemg.py` on each
held-out validation list. Its seed is 100, batch size 1, shuffled, no workers.
It does not switch the model to evaluation mode. Both condition forwards
are retained to preserve the random sequence. The paper used this native
score rounded to three decimals per fold. The report preserves unrounded
`native_replay` separately from `full_eval`. This difference is not rounding
noise. We have not isolated the individual effects of dropout, batch size
and order.

| Shared person, Pose2EMG | Archived | Native replay | Full eval |
| --- | ---: | ---: | ---: |
| Subject0 | 27.356 | 27.355742 | 27.430754 |
| Subject1 | 23.508 | 23.508104 | 23.380793 |
| Subject2 | 17.223 | 17.222926 | 17.703151 |
| Subject3 | 17.649 | 17.649149 | 17.886150 |
| Subject4 | 17.006 | 17.005986 | 17.315657 |
| Subject5 | 15.592 | 15.592349 | 15.735844 |
| Subject6 | 18.049 | 18.048672 | 18.191073 |
| Subject7 | 16.684 | 16.684327 | 16.827183 |
| Subject8 | 14.152 | 14.151992 | 14.423170 |
| Subject9 | 17.479 | 17.479208 | 17.620824 |
| Equal-fold mean | 18.4698 | 18.469845 | 18.651460 |

This table is the archived replay comparison. New adapter spot checks on
retained models reproduced ID 42.30974 mm / 10.55065 RMSE, shared Subject0
94.74190 mm / 27.355742 native RMSE, shared ElbowPunch 20.31123 full RMSE,
strict Subject0 98.30214 mm / 30.49426 RMSE and strict ElbowPunch 69.32909 mm.
These are fixed-weight checks, not a guarantee about newly trained weights.
