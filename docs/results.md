# Main results (Table 1)

Each cell shows the **bare backbone** followed by **the same backbone with
GPDNet**. Bold indicates the lower error. These are the camera-ready scores,
not results from a new training run.

- **ID:** new clips from known groups.
- **Shared:** Stage 1 uses paired training clips across groups; Stage 2
  excludes the held-out group from training.
- **Strict:** neither stage trains on the held-out group. Selection uses
  source data only.

## MIA: EMG to pose (MPJPE, mm)

| Backbone | ID | Shared person | Shared exercise | Strict person | Strict exercise |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvTrans | **42.31** → 47.95 | 103.63 → **80.11** | 107.60 → **84.83** | **101.24** → 101.64 | 106.90 → **102.49** |
| BiLSTM | 51.76 → **50.10** | 100.45 → **88.22** | 100.42 → **88.77** | 102.61 → **101.65** | 104.65 → **103.47** |
| FConv | **42.71** → 43.73 | 100.04 → **86.75** | 101.63 → **87.96** | 102.79 → **101.80** | 104.58 → **102.65** |

## MIA: pose to EMG (raw RMSE)

| Backbone | ID | Shared person | Shared exercise | Strict person | Strict exercise |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvTrans | 10.55 → **10.48** | 18.47 → **16.06** | 19.94 → **17.39** | 20.22 → **17.99** | 21.48 → **19.63** |
| BiLSTM | **10.58** → 10.80 | 17.39 → **15.90** | 18.61 → **17.25** | 18.11 → **17.85** | 20.27 → **20.20** |
| FConv | **10.21** → 10.51 | 17.80 → **16.00** | 18.96 → **17.48** | 18.79 → **18.67** | 20.65 → **20.33** |

## Gait120: EMG to angles (RMSE, degrees)

| Backbone | ID | Shared person | Shared exercise | Strict person | Strict exercise |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvTrans | 7.74 → **7.49** | 9.10 → **8.69** | 11.22 → **9.23** | 8.72 → **8.64** | 12.04 → **11.93** |
| BiLSTM | 7.69 → **7.19** | 9.37 → **8.75** | 11.21 → **9.04** | 9.00 → **8.70** | 12.21 → **11.83** |
| FConv | 7.87 → **7.42** | 9.79 → **8.78** | 11.35 → **9.32** | 9.32 → **8.71** | 11.98 → **11.96** |

## Gait120: angles to EMG (standardized RMSE)

| Backbone | ID | Shared person | Shared exercise | Strict person | Strict exercise |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvTrans | **0.7305** → 0.7338 | 0.7394 → **0.7301** | 0.7789 → **0.7624** | 0.8094 → **0.8077** | 0.8558 → **0.8550** |
| BiLSTM | 0.7194 → **0.7068** | 0.7505 → **0.7397** | 0.7853 → **0.7611** | 0.8179 → **0.8121** | **0.8623** → 0.8651 |
| FConv | 0.7234 → **0.7224** | 0.7624 → **0.7440** | 0.7935 → **0.7654** | 0.8295 → **0.8165** | **0.8757** → 0.8764 |

## Scoring notes

- MIA ID averages 15 exercise groups equally. The two OOD columns per
  protocol average 10 person folds or 15 exercise folds with equal weights.
  Shared MIA uses the same validation clips for selection and reporting.
- For MIA pose, targets are relative to joint 8. Only ConvTrans ID and shared
  runs also re-center predictions. All other MIA pose comparisons retain the
  predicted root offset. Compare within each pair. The official ConvTrans
  baseline uses Cond for ID/shared and NoCond for strict OOD.
- Gait120 person OOD pools all test windows from 18 participants in a fixed
  84/18/18 split. Exercise OOD averages seven activity folds. The CLI uses
  `pose` to denote the six right-leg angles on this dataset.

## Check the numbers

Run `python -m gpdnet.reproduce` to aggregate the [fold scores](../gpdnet/benchmarks/reference.csv).
The [OOD summary](ood_reference.csv) contains the 48 OOD comparisons at
full precision. See [protocols](experiments.md) and [reproduction](reproduction.md)
for training commands and the extent of independent checks.
