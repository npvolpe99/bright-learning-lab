# BRIGHT Learning Lab

A hands-on Python model-training project inspired by the CVPR 2026 BRIGHT
challenge, for civilian natural-disaster response research. Start with a tiny
neural network, understand the dataset and measurements, then discuss more
advanced research directions.

**Important distinction:** BRIGHT's official task is multimodal instance
segmentation (individual building outlines and damage classes), not LLM
training. This first experiment is intentionally simpler: it predicts the
distribution of damage labels across a tile using non-spatial image summaries.
It does not identify individual buildings or generate maps, and its metrics
are **not comparable** to the competition's instance-level mAP.

## 1. Run the learning loop in minutes

### Windows quick setup

Download the repository ZIP (Code → Download ZIP) and extract it, or clone
the repository with Git. Open the extracted project directory and double-click
`setup-windows.cmd`. Review the script first if you like. It detects Python
3.12, offers to install missing Python via Microsoft WinGet, creates a local
virtual environment, installs dependencies, runs the synthetic demo and tests,
then offers Git and VS Code if they are missing. Optional installers require
your confirmation. No administrator-level changes are requested by the script,
although the application installers may prompt, and no large imagery or
paid compute is used.

If the script asks you to restart the terminal, close it and run it again.
The exercise is intended for a personal machine, not a managed work device.

### Manual setup

Python 3.10–3.12 recommended. From this repository:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m bright_lab.train --demo --epochs 30
python -m unittest discover -s tests
```

On macOS/Linux use `source .venv/bin/activate` instead.
The demo uses artificial data, trains on CPU, and verifies the code without
downloading satellite imagery. It does not measure real disaster performance.

## 2. Obtain the original data

See [BRIGHT dataset card](https://huggingface.co/datasets/Kullervo/BRIGHT)
and [official challenge](https://chrx97.com/challenge.html). Download
`pre-event.zip` (~9.9 GB), `post-event.zip` (~3.29 GB) and
`cvprw26_trainval_instance_labels.zip` (~31 MB) from the dataset's
[Files tab](https://huggingface.co/datasets/Kullervo/BRIGHT/tree/main).
Allow extra disk space for extracted images. Keep the source archives and
data out of Git. Extract only the specified natural-disaster events.
Keep the original filenames in this layout. The included extractor selects
the learning subset without unpacking unrelated events or writing path
names from the archive outside the chosen data directory:

```bash
python -m bright_lab.extract path/to/cvprw26_trainval_instance_labels.zip
python -m bright_lab.extract path/to/pre-event.zip path/to/post-event.zip
```

Expected layout:

```text
data/BRIGHT/
  pre-event/                 # *_pre_disaster.tif
  post-event/                # *_post_disaster.tif
  target_instance_level/     # *_instance_damage.json
```

Start with the annotation zip alone to examine sample and class counts:

```bash
python -m bright_lab.train --audit
```

The selected learning subset uses Haiti and Morocco earthquakes and Hawaii
wildfire for training, and Libya flood for validation. Empty annotations
are retained in the audit but excluded from proportion regression.
Do not use withheld labels; this is a separate event-disjoint learning
split, not the official challenge validation protocol.

## Optional: small real-data experiment

If you have the instance label archive but want to avoid downloading 13 GB
of imagery, install the optional archive reader and fetch the reproducible
32-tile exercise (8 labeled/nonempty tiles per natural-disaster event):

```bash
python -m pip install remotezip
python -m bright_lab.sample --per-event 8 --seed 42
python -m bright_lab.train --epochs 30 --modality both --output runs/real-small.json
```

Run in a clean data directory containing the annotations before sampling,
so the training command uses precisely the selected imagery. If the public
archive server does not support byte ranges, use the full archive method.
This tiny sample is a plumbing check, not a credible benchmark.

## 3. Train and compare

Once the matching imagery is present:

```bash
python -m bright_lab.train --epochs 30 --limit-per-event 10 --output runs/small.json
python -m bright_lab.train --epochs 50 --output runs/both.json --checkpoint runs/both.joblib
python -m bright_lab.train --modality optical --epochs 50 --output runs/optical.json
python -m bright_lab.train --modality sar --epochs 50 --output runs/sar.json
```

The model learns from five summary statistics per channel (RGB and/or SAR)
using a small multilayer perceptron. Standardization is fit on the training
set alone. Each run prints training loss, training and validation mean
absolute error (MAE), and saves loss curves, final metrics, class-specific
errors, and a simple mean-label baseline in JSON. Lower MAE is better.
Compare modalities using identical data; missing-image counts are reported
and unequal sample sets can invalidate a comparison. Predictions are
normalized to sum to one but are **not calibrated confidence estimates**. An optional checkpoint stores the trained model and scaler locally for later examination; only load joblib files you created yourself.
The output is research-only; it is not a validated emergency decision tool.

## Expand the training set without changing validation

After the original 32-pair experiment, run:

```bash
python -m bright_lab.expand --target 20 --dry-run
python -m bright_lab.expand --target 20
python -m bright_lab.train --epochs 30 --modality both --output runs/expanded-both.json
```

This retains your original 24 training pairs and adds only natural-disaster
training pairs, up to 60 total (20 per event), preserving the same eight
validation pairs. The study is a controlled data-size comparison on this
small validation set, not independent final-test performance. Keep the
previous run's metrics to compare. Do not reuse the validation set as a
final unbiased test after tuning decisions.

## See what the model is doing

After running the small combined imagery experiment with
`--checkpoint runs/real-both.joblib`, install the optional plotting package:

```bash
python -m pip install matplotlib
python -m bright_lab.visualize --sample libya-flood_00000034
```

Open `runs/visual-model.png` to see the original paired imagery (contrast
stretched for display), actual standardized input features, and predicted
versus reference proportions on one labeled natural-disaster validation tile.
This is an educational visualization, not a building-level damage map. Use
only checkpoints you trained yourself.

## Cross-event validation experiment

After the original sampling or expansion, rotate which of the four historical
natural disaster events is held out:

```bash
python -m bright_lab.cross_validate --epochs 30 --modality both --output runs/cv-both.json
python -m bright_lab.cross_validate --epochs 30 --modality sar --output runs/cv-sar.json
```

Eight complete labeled pairs per event are sampled with the same seed; every
fold trains on three events and evaluates the fourth. Outputs include each
fold's training curves, baseline, and validation metrics. Interpret this as
exploratory cross-validation, not independent final test performance.

## Experiment results

[Experiment 01: first real-data run](EXPERIMENT_01.md) records the CPU training comparison and the generalization gap.

[Experiment 02: expansion on Windows](EXPERIMENT_02.md) records Nick's actual reported larger-sample results and compares them against the original run.

## Learning roadmap

- Run the demo, inspect the training curve, and change epochs or the random seed.
- Audit labels. Which category dominates? What would a naive predictor do?
- Run the small imagery experiment and compare it against the mean baseline.
- Compare optical-only, SAR-only, and both modalities on matched samples.
- Study overfitting, domain shift, and what an LLM/VLM would add for communicating
  human-reviewed disaster summaries.

## Sources and licensing

- [Challenge description](https://chrx97.com/challenge.html).
- [Official baseline documentation](https://github.com/ChenHongruixuan/BRIGHT/tree/master/cvprw26):
  the original competition has concluded; it reports Mask R-CNN and segmentation mAP.
- Chen et al., *Bright: a globally distributed multimodal building damage
  assessment dataset with very-high-resolution for all-weather disaster response*,
  Earth System Science Data (2025), [DOI](https://doi.org/10.5194/essd-17-6217-2025).
- Original data have event-specific imagery and annotation licenses; consult the
  dataset card, retain attribution, and do not redistribute data here.

This independent educational code contains no original imagery, credentials,
private data, or contest submissions. Scope: historical civilian natural
disaster analysis only.
