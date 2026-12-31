# Experiment 01: a small real-imagery training run

**Purpose:** Verify the learning workflow using actual public BRIGHT historical natural-disaster imagery. This is not the official instance-segmentation metric or a credible leaderboard experiment.

## Design

- Eight reproducibly sampled labeled nonempty tiles per event (seed 42).
- Train: 24 tiles from Haiti earthquake, Hawaii wildfire, and Morocco earthquake.
- Validation: eight disjoint Libya flood tiles.
- Each modality uses precisely the same samples; 30 training epochs.
- Target: per-tile aggregate damage-class proportions, not individual building detections.
- Intentionally excluded unavailable image files from the small exercise. No imagery, annotations, or checkpoints are committed to Git.

## Results

MAE is the mean absolute difference in predicted versus true class proportions, expressed below in percentage points. Lower is better. Dominant-class accuracy measures only the most prevalent label per tile.

| Model | Final training MAE | Validation MAE | Dominant-class accuracy | CPU run time | Peak memory |
|---|---:|---:|---:|---:|---:|
| Mean-label baseline | — | 37.2 | 50.0% | — | — |
| Optical only | 5.9 | 47.8 | 12.5% | 6.51 s | 187 MiB |
| SAR only | 12.1 | 37.1 | 37.5% | 6.95 s | 183 MiB |
| Both | 6.5 | 46.6 | 12.5% | 6.77 s | 187 MiB |

## Interpretation

The combined-input model did not outperform the naive baseline on the held-out flood event. SAR-only was effectively tied in MAE and worse in dominant-class accuracy. This is useful: more input modalities do not automatically improve a model. A small and event-shifted validation set cannot establish whether one input is genuinely superior. Low training error and high validation error can flag a generalization gap; they do not by themselves identify its cause.

## Try it yourself

Follow the [small-data setup in README](README.md#optional-small-real-data-experiment). Compare the recorded [epoch metrics](experiments/01_metrics.json), then vary the epoch count and watch how training versus validation error changes (without choosing settings based on the final evaluation event). Keep the test event independent.

No GPU was used. These are wall-clock times and memory measurements for the small model and raster-reading pipeline, not download time or a guarantee for different machines.
