# Experiment guide

## Protocols

Each invocation trains one model. For **ID** and **shared** experiments,
train Stage 1 once with `--protocol id`. For **strict** experiments, repeat
Stage 1 for each fold with the exact Stage 2 protocol and fold. Each
direction and backbone needs its own Stage 2 run.

| Stage 2 protocol | MIA fold | Gait120 fold | Stage 1 protocol |
| --- | --- | --- | --- |
| `id` | omit | omit | `id` |
| `shared-person` | Subject0 to Subject9 | omit | `id` |
| `shared-exercise` | one of 15 exercises | one of 7 activities | `id` |
| `strict-person` | Subject0 to Subject9 | omit | `strict-person` |
| `strict-exercise` | one of 15 exercises | one of 7 activities | `strict-exercise` |

**MIA.** Shared pretraining sees all groups in the training pool. Stage 2
excludes the target group from optimization, but the historical protocol uses
the same validation list for selection and reporting. ID also uses validation
for reporting. Strict OOD instead removes the held-out group from both stages
and their normalization statistics. For each outer training set, sort the
remaining subject identifiers and use index `602 % number_of_subjects` as
source validation. The test group never selects the checkpoint.

Exercise keys: `ElbowPunch`, `FrontKick`, `FrontPunch`, `HighKick`, `HookPunch`,
`JumpingJack`, `KneeKick`, `LegBack`, `LegCross`, `RonddeJambe`, `Running`,
`Shuffle`, `SideLunges`, `SlowSkater`, `Squat`.

**Gait120.** ID and shared pretraining use whole trials per person and action:
the last trial is test, the penultimate is validation, and earlier trials are
training. With two trials, use train/test; with one, train only. Shared
normalization uses all training trials. Shared-person additionally intersects
each pool with the corresponding 84/18/18 subject split. Shared-exercise
retains source activities in train and target activity in validation/test.
Strict-person uses all trials of disjoint train/validation/test subjects.
Strict-exercise uses only source activities for training and validation,
with held-out activity test trials for reporting. Both strict variants fit
their statistics on the corresponding training fold.

Activity keys: `LevelWalking`, `StairAscent`, `StairDescent`, `SlopeAscent`,
`SlopeDescent`, `SitToStand`, `StandToSit`.

### Gait120 example

```bash
python -m gpdnet.train 1 --dataset gait120 --data data/gait120/prepared_30frames \
  --protocol strict-person --output runs/gait/strict-person/prior
python -m gpdnet.train 2 --dataset gait120 --data data/gait120/prepared_30frames \
  --protocol strict-person --task emg2pose --backbone fconv \
  --prior runs/gait/strict-person/prior/best.pt --output runs/gait/strict-person/fconv
python -m gpdnet.evaluate runs/gait/strict-person/fconv/best.pt \
  --data data/gait120/prepared_30frames
```

The CLI uses `pose` for the motion stream on either dataset. For Gait120 this
means angles, denoted `angle` in the reference CSV.

## Training details

| Setting | MIA | Gait120 |
| --- | --- | --- |
| Prior updates / batch | 6,000 / 256 | 3,200 / 64 |
| Predictor updates / batch | ID 20,000, OOD 10,000 / 64 | 3,200 / 64 |
| Validation interval, stages 1 / 2 | 200 / 400 | 200 / 200 |
| Prior seed | 602 | 602 |
| Predictor seed | EMG2Pose 621 for ConvTrans or strict, otherwise 620 | EMG2Pose 621, Pose2EMG 620 |

The prior uses 256 codes of dimension 256, EMA decay 0.99 and a shared
action classifier. It starts with 200 updates without quantization or cross
reconstruction, initializes the table with K-means on 5,000 latent vectors,
then adapts the codebook for 100 updates before full training. Self and
cross SmoothL1 terms have weights 10 and 5. The four classification terms
use a shared weight of 0.1. The commitment coefficient ramps to 1.5.
Stage 1 uses AdamW with 600-step warmup and cosine decay from 0.001 to
0.00006. Stage 2 uses AdamW with cosine decay from 0.0001 to 0.000008,
weight decay 0.0001 and gradient clipping at norm 1.

Encoder weights receive no gradients in Stage 2. The original MIA ConvTrans
recipe allows the EMA lookup table to update on observed training inputs
without resetting dead codes. Use `--freeze-ema` for a fixed table. MIA
BiLSTM/FConv and all Gait120 runs already keep it fixed. Evaluation never
updates the table. The predictor only stores the active input encoder.

## Controls

- `--backbone convtrans`, `bilstm` or `fconv`: stage-specific temporal architecture.
- `--fusion dpfd` (default): internal subtraction and shared temporal correction.
- `--fusion add`: single-path addition of the projected prior, a local control.
- `--fusion bare`: no prior features or DPFD. Where the MIA Pose2EMG recipe
  uses standardized targets, supply the same `--prior` for target statistics
  only. Omitting it trains in raw units.
- `--tokens 1`, `2`, `4` or `8` on Stage 1: retrain the prior and then the
  predictor. Zero tokens means a bare backbone, not an all-zero codebook.

## Reading results

Use `best.pt` selected on validation. MIA pose checkpoint selection uses
coordinate RMSE. For reporting, ground truth is relative to joint 8.
Only ConvTrans ID and shared OOD subtract the predicted joint 8 as well
(`root8_mpjpe_mm`). BiLSTM, FConv and all strict runs use the stored prediction without
this extra subtraction (`stored_mpjpe_mm`). Both average Euclidean distances
over frames and joints in millimeters; the evaluation JSON reports both
under `all_metrics`. Single-modality NumPy export always centers predicted
MIA poses and therefore cannot reconstruct the stored-coordinate metric.
MIA Pose2EMG always reports raw RMSE. For strict BiLSTM and FConv the
training loss also uses raw EMG, for both the bare and augmented models.
The other MIA GPDNet runs use Stage 1 statistics to standardize EMG targets
for training and invert that transformation for scoring.
ID averages the 15 exercise errors equally. For MIA OOD and
Gait120 exercise OOD, average the per-fold JSON `value` fields with equal
weight, not by window count. Gait120 person OOD is a single fixed test
split: pool all windows. Report angles in degrees and EMG in standardized
units.

[Reference CSV](ood_reference.csv) contains historical aggregate results, not
predictions or a regression tolerance for retraining. MIA shared ConvTrans
uses the conditioned official comparison; strict uses the source-selected
unconditioned control. The local bare ConvTrans is an unconditioned
architectural control trained by this code, not the upstream baseline
trainer. Use the [upstream code](https://github.com/mchiquier/musclesinaction)
for official baselines. The default DPFD training path preserves the original
initialization draws for discarded layers without storing them in the model.
GPU kernels, library versions, worker settings and optimization trajectories
can still differ. Neither a frozen output adapter nor distillation is used.
