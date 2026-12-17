# Data preparation

Keep data outside the tracked source. No downloads run automatically.

## Muscles in Action

Obtain the [official repository](https://github.com/mchiquier/musclesinaction)
and the dataset referenced by its README. The loader only needs the official
split text files and two arrays per clip. Point `--data` at the **parent** of
`MIADatasetOfficial`, not the train directory. The upstream Python package
and its environment are not required.

```text
data/mia/
  MIADatasetOfficial/
    train/Subject0/ElbowPunch/1000/
      emgvalues.npy
      joints3d.npy
    val/...
  musclesinaction/ablation/
    datasetsplits/train.txt
    generalization_ID_nocond_exercises/val*.txt
    generalization_ID_nocond_people/{train.txt,valSubject*.txt}
    generalizationexercises/{train_*.txt,val_*.txt}
```

Use `emgvalues.npy` (30 x 8), not the pre-standardized arrays. Keep the first
25 joints and subtract joint 8 independently at each frame. The ID split has
19,563 training windows and 4,777 validation windows. Use the union of the
15 per-exercise lists; the generic upstream `datasetsplits/val.txt` is not
this evaluation set.

These lists isolate paths, not frames. See the [ID audit](results.md#mia-id-sensitivity)
before interpreting them. The separate [official control](official_mia.md)
also reads `joints2d.npy` and the original ID trainer order from
`generalization_ID_nocond_exercises/train.txt`. It needs the external checkout.

## Gait120

Obtain [Gait120 v1](https://doi.org/10.6084/m9.figshare.27677016.v1).
Extract the processed EMG MATLAB tables and joint angles for all 120 people
without flattening the subject, action or trial directories:

```text
data/gait120/extracted/
  S001/
    EMG/ProcessedData.mat
    JointAngle/LevelWalking/Trial01/step01.mot
    JointAngle/...
  ...
  S120/...
```

The MATLAB reader uses a different NumPy stack. Prepare data in a separate
environment, then return to the training environment:

```bash
python -m venv .venv-gait
.venv-gait/bin/python -m pip install mat-io==0.4.2
.venv-gait/bin/python scripts/prepare_gait120.py data/gait120 --inspect
.venv-gait/bin/python scripts/prepare_gait120.py data/gait120
```

Use `--data data/gait120/prepared_30frames` for both stages and evaluation.
The script saves raw synchronized windows, audit records and split metadata.
The loader fits normalization statistics separately for the requested protocol.
New caches store a SHA-256 digest of each subject's raw MAT and ordered motion
files, and one of the generated NPZ. Rerun preparation to check raw inputs;
training reads only prepared files and checks NPZ hashes when present. An old
cache without hashes can still be read but cannot verify signal provenance.
For changed inputs or legacy caches, prepare in a fresh directory. Never
replace a failed digest with one computed from unverified files.

The official 2,000 Hz envelope is averaged in groups of 20 to align with 100 Hz
motion. Windows are 30 samples with stride 15, never crossing a cycle boundary.
There is no additional MVC calibration or phase resampling. The six angles,
in order, are right hip flexion, adduction, rotation, knee angle, ankle angle
and subtalar angle. Use the EMG column order recorded in `READY.json`.
Do not substitute whole-body joint positions for the six angles.

## Check a split without training

```bash
python -c "from gpdnet.data import load_splits; s = load_splits('mia', 'data/mia', 'strict-person', 'Subject0'); print(len(s.train), len(s.dev), len(s.test['Subject0']))"
```

Expected for Subject0: 11,123 / 1,201 / 1,724. For Gait120 strict-person,
the expected window counts are 34,942 / 7,429 / 7,594.
