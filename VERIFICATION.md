# First verification

Five automated tests passed on Python 3.12. The synthetic training loop ran for 30 epochs: validation MAE 0.1553 versus a mean baseline 0.2871. This is **not real imagery performance**.

I independently downloaded the official annotation archive and audited the four historical natural-disaster events selected for this exercise. The script read 736 annotation files. No imagery was downloaded for that initial check. See [Experiment 01](EXPERIMENT_01.md) for the subsequent verified small real-data run.

| Event | Tiles | Empty tiles | Intact | Damaged | Destroyed |
|---|---:|---:|---:|---:|---:|
| haiti-earthquake | 63 | 2 | 15527 | 120 | 9 |
| hawaii-wildfire | 56 | 0 | 1023 | 347 | 2164 |
| libya-flood | 109 | 11 | 6248 | 2934 | 419 |
| morocco-earthquake | 508 | 310 | 5735 | 48 | 7 |

The distribution underscores why accuracy alone can be misleading. Source: [BRIGHT annotation archive](https://huggingface.co/datasets/Kullervo/BRIGHT/tree/main).
