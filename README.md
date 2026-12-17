# GPDNet: Bidirectional Joint-Muscle Alignment via Discrete Global Priors and Prior-Guided Residualization

**AAAI 2027** | Tengwei Li, Pengfei Ren, Chu Tang, Zhou Xue

[Data](docs/data.md) · [Main results](docs/results.md) · [Reproduction](docs/reproduction.md) · [Training recipes](docs/experiments.md) · [Citation](#citation)

GPDNet predicts motion from surface electromyography (EMG) or muscle activity
from motion. It learns from synchronized clips but needs **only the observed
modality** at inference. Train a separate predictor for each direction.

This PyTorch implementation covers the main experiments on **Muscles in Action
(MIA)** and **Gait120** with ConvTrans, BiLSTM and FConv. It includes source
code and numerical results, not datasets, pretrained weights or upstream trainers.

> **MIA evaluation limits.** ID is not a frame-independent test: 594 of 4,777
> reporting windows share at least one exact paired frame with training.
> The shared prior was selected on those 4,777 windows, including groups later
> held out in shared OOD. Use strict OOD for source-only selection.
> See the [overlap check and sensitivity results](docs/results.md#mia-id-sensitivity).
> [Official ConvTrans](docs/official_mia.md) uses a different training budget
> and a historical scoring exception. ID Pose2EMG needs an external checkpoint.

## Quick start

Use Python 3.10 or newer and install PyTorch for your platform. From the
repository root, run these checks without a dataset or GPU:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m gpdnet.reproduce --dataset mia --backbone convtrans
```

The last command aggregates **archived** scores. It prints ten comparisons:
two prediction directions for ID, shared person/exercise OOD and strict
person/exercise OOD. It does not train or evaluate a model.

The reference environment used Python 3.10, PyTorch 2.3.0, NumPy 1.23.5
and scikit-learn 1.7.2. Use a GPU for full training runs. Training and
evaluation accept `--device cpu` or `--device cuda`.

## How it works

1. **Learn a shared vocabulary.** Two encoders map paired 30-frame clips to
   eight ordered tokens each. They query the same 256-entry codebook.
   Each decoder reconstructs its target from either modality.
2. **Predict from one stream.** The frozen input encoder retrieves a reference.
   Discrete-Prior Frequency Decomposition (DPFD) subtracts a learned fraction
   of this reference from each frame's features. The residual and reference
   pass through the same temporal network. A learned gain controls how much
   reference information returns to the prediction.

Under strict OOD, adding GPDNet reduced error in **21 of 24** comparisons
against the matching backbone. See [Table 1](docs/results.md) for all
comparisons, including the three exceptions.

## Reproduce the results

| Goal | What you need | Entry point |
| --- | --- | --- |
| Recompute the 60 aggregate comparisons | Installed package only | `python -m gpdnet.reproduce` |
| Check the exact split lists and order | Dataset | [Split verification](docs/reproduction.md#verify-data) |
| Train from scratch | Dataset and compute | [Command generator](docs/reproduction.md#train-from-scratch) |
| Run the official MIA ConvTrans control | External MIA checkout and CUDA | [Baseline guide](docs/official_mia.md) |
| Score your trained predictor | Dataset and your Stage 2 checkpoint | [Evaluation](docs/reproduction.md#evaluate-a-predictor) |

No author checkpoint is needed to train GPDNet. The [reproduction guide](docs/reproduction.md)
distinguishes the 408 archived pairs from fixed-weight checks and new training
runs. We have not verified full-budget retraining of the entire matrix.

## Train and evaluate

See [data preparation](docs/data.md) before running these commands. This example
uses a single shared MIA prior, then trains a predictor for the Subject0 holdout.
The same Stage 1 checkpoint can be reused for ID and all shared folds.

```bash
python -m gpdnet.train 1 --data data/mia --output runs/mia/prior
python -m gpdnet.train 2 --data data/mia --task emg2pose \
  --protocol shared-person --fold Subject0 --backbone convtrans \
  --prior runs/mia/prior/best.pt --output runs/mia/shared-person/Subject0/emg2pose
python -m gpdnet.evaluate runs/mia/shared-person/Subject0/emg2pose/best.pt \
  --data data/mia --output runs/mia/shared-person/Subject0/emg2pose/metrics.json
```

For **strict OOD**, train a new prior *for that fold*. Both stages use
source-only validation. The Stage 2 loader rejects a shared or wrong-fold prior.

```bash
python -m gpdnet.train 1 --data data/mia --protocol strict-exercise \
  --fold ElbowPunch --output runs/mia/strict-exercise/ElbowPunch/prior
python -m gpdnet.train 2 --data data/mia --protocol strict-exercise \
  --fold ElbowPunch --task pose2emg --backbone bilstm \
  --prior runs/mia/strict-exercise/ElbowPunch/prior/best.pt \
  --output runs/mia/strict-exercise/ElbowPunch/pose2emg
python -m gpdnet.evaluate runs/mia/strict-exercise/ElbowPunch/pose2emg/best.pt --data data/mia
```

Each training command writes a configuration, `best.pt` and `last.pt` to a new
run directory. These are inference checkpoints, not optimizer snapshots.
Use a different directory for every task, backbone, seed or fold.
See [training recipes](docs/experiments.md) for Gait120, fold names,
metrics, schedules and baseline provenance.

## Predict a single modality

Give a batch of raw input clips in a NumPy file. A Stage 2 checkpoint contains
the active encoder, codebook and statistics: no Stage 1 file, target signal,
participant ID or exercise label is needed.

```bash
python -m gpdnet.evaluate runs/mia/shared-person/Subject0/emg2pose/best.pt \
  --input clips.npy --output predictions.npy --device cpu
```

| Dataset | Motion array | EMG array |
| --- | --- | --- |
| MIA | `[N, 30, 25, 3]`, meters, BODY_25 | `[N, 30, 8]`, raw EMG |
| Gait120 | `[N, 30, 6]`, right-leg angles in degrees | `[N, 30, 12]`, aligned envelope |

For `emg2pose`, supply EMG and expect motion. For `pose2emg`, supply motion
and expect EMG. MIA motion predictions are root-relative, not global trajectories.
Gait120 predictions are returned in dataset units even when the evaluation
metric uses standardized EMG.

For published scores use `--data`, not exported NumPy predictions. The MIA
pose evaluator reports [both root conventions](docs/results.md#scoring-notes).

## Code map

- [Prior](gpdnet/prior.py), [temporal modules](gpdnet/temporal.py) and [EMA quantizer](gpdnet/quantizer.py)
- [DPFD and backbones](gpdnet/model.py)
- [Splits and preprocessing](gpdnet/data.py)
- [Training](gpdnet/train.py) and [evaluation](gpdnet/evaluate.py)

## Citation

Please cite our paper using [BibTeX](citation.bib) or [CITATION.cff](CITATION.cff):

```bibtex
@inproceedings{li2027gpdnet,
  author    = {Li, Tengwei and Ren, Pengfei and Tang, Chu and Xue, Zhou},
  title     = {{GPDNet}: Bidirectional Joint-Muscle Alignment via Discrete Global Priors and Prior-Guided Residualization},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgments

The original GPDNet code is available under the [MIT License](LICENSE).
Third-party software and datasets remain subject to their own terms.
See [third-party provenance](THIRD_PARTY.md) before using external resources.

The ConvTrans design and MIA protocols follow [Muscles in Action](https://github.com/mchiquier/musclesinaction)
by Chiquier et al. The Gait120 experiments use the [Gait120 dataset](https://doi.org/10.6084/m9.figshare.27677016.v1)
by Boo et al. Please cite the respective dataset publications and observe the
upstream terms when obtaining or using their data.
