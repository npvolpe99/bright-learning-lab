# Experiment 02: increase the training sample

## Question

Does increasing the amount of data improve prediction of aggregate natural-disaster damage-class proportions on the same eight held-out Libya flood tiles?

## Setup

- Baseline experiment: 24 training tiles (8 each from Haiti earthquake, Hawaii wildfire, Morocco earthquake).
- Expansion: 60 training tiles (20 each from the same three events); the original 24 were retained.
- Exactly the same eight Libya flood validation pairs; 30 epochs; same neural network and seed (42).
- Windows laptop, CPU only.

## Results reported by Nick on his Windows laptop

MAE is error in percentage points of the predicted share of each category, not an individual-building accuracy score.

| Training pairs | Input | Training MAE | Validation MAE | Naive mean-label baseline MAE |
|---:|---|---:|---:|---:|
| 24 | Optical | 5.89 | 47.79 | 37.19 |
| 24 | SAR | 12.15 | 37.08 | 37.19 |
| 24 | Both | 6.55 | 46.57 | 37.19 |
| 60 | Both | 7.97 | 43.96 | 36.38 |
| 60 | SAR | 13.77 | 37.95 | 36.38 |

The original results reproduced the earlier cloud-computer run to rounding
precision. The expanded results are user-reported. Only the reported epoch-30
metrics and baseline have been transcribed here; full local logs were not
transferred.

Combined validation MAE improved by 2.61 percentage points with extra data,
but still trailed the updated simple baseline by 7.58 points. SAR-alone
validation MAE worsened 0.87 points, and the new baseline was better than
either trained model. This limited experiment cannot establish causality
or general performance. More data did not automatically improve every
configuration. The imbalance between damage labels and different disaster
types are plausible contributors, not proven explanations.

## Next: rotate the held-out event

Use `bright_lab.cross_validate` to compare each of the four natural-disaster
events as the held-out validation fold. Each fold uses an equal sample size,
and a fresh instance of the model with preprocessing fit only to the
training portion. This is exploratory cross-validation, not an untouched
final evaluation or the official BRIGHT challenge metric. The current
validation data have already informed our research choices.

No raw imagery, individual annotations, or model checkpoints belong in Git.
