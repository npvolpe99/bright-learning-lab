# Resume here — 31 December 2026

**Status: paused after Experiment 2.** The code, reported aggregate metrics and prior experiment notes are committed. Cross-event validation is the next experiment; no results from that experiment have been reported yet.

## What we accomplished
- Set up Python and a virtual environment on Nick's Windows laptop, ran the synthetic demo, and reproduced the real-data exercise.
- Used actual BRIGHT competition imagery and annotations for historical civilian natural disasters (Haiti and Morocco earthquakes, Hawaii wildfire, Libya flood).
- Trained a small CPU-only neural network on image-level summary statistics to predict aggregate class proportions, not individual-building locations or classes.
- Compared optical, SAR and combined inputs; increased the training set from 24 to 60 paired tiles, keeping eight Libya flood validation pairs fixed.

See [Experiment 1](EXPERIMENT_01.md), [Experiment 2](EXPERIMENT_02.md), and [reported Windows metrics](experiments/windows_reported_results.json). MAE measures mean absolute error in predicted proportions, not classification accuracy.

| Last expanded runs | Training MAE (percentage points) | Validation MAE (percentage points) |
|---|---:|---:|
| Combined | 7.97 | 43.96 |
| SAR | 13.77 | 37.95 |
| Simple mean-label baseline | — | 36.38 |

Neither expanded model beat the baseline. The unanswered question is whether difficulty is specific to the Libya flood or also occurs with other held-out events. The small samples are exploratory and cannot support a general performance claim.

## Preserve your local work
Keep the entire extracted `bright-learning-lab` project folder, especially `data/`, `runs/` and `.venv/`. Back it up locally if possible. The original imagery, labels, full local run logs and model checkpoint files are intentionally excluded from Git. The GitHub repository contains the reproducible source and reported metrics, not these local files. The code can be downloaded again if necessary; the environment can be recreated and the data reacquired using [README.md](README.md).

## Resume on Windows
Open Command Prompt in the existing project folder. For the current extraction location:

```cmd
cd /d "%USERPROFILE%\Downloads\bright-learning-lab-windows\bright-learning-lab"
```

If `bright_lab\cross_validate.py` is not present, copy [the current script](bright_lab/cross_validate.py) into that directory's `bright_lab` folder. If you already completed the experiment, preserve `runs\cv-both.json` and share the results instead of rerunning it.

Otherwise, the planned next command is:

```cmd
.venv\Scripts\python.exe -m bright_lab.cross_validate --epochs 30 --modality both --output runs/cv-both.json
```

This is four leave-one-event-out folds using eight complete pairs per event; compare each held-out event's aggregate MAE against its mean-label baseline. Share the printed summary table or JSON results with Tod. No additional compute rental or full dataset download is needed for this experiment. The Windows run is not yet verified.

Keep the exercise strictly focused on historical civilian natural-disaster aggregate damage distributions.
