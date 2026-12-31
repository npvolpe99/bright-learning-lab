"""Read original BRIGHT annotations and summarize imagery (no coordinates)."""
from pathlib import Path
import json
from collections import Counter
import numpy as np

# Deliberately limit this exercise to historical natural-disaster events.
TRAIN_EVENTS = frozenset({"haiti-earthquake", "hawaii-wildfire", "morocco-earthquake"})
VALID_EVENTS = frozenset({"libya-flood"})
CLASSES = ("intact", "damaged", "destroyed")
SUFFIX = "_instance_damage.json"

def event_name(sample_id):
    return sample_id.rsplit("_", 1)[0]

def read_counts(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if len(data["images"]) != 1:
        raise ValueError(f"{path}: expected one image")
    image_id = data["images"][0]["id"]
    expected = {1: "intact", 2: "damaged", 3: "destroyed"}
    if {c["id"]: c["name"] for c in data["categories"]} != expected:
        raise ValueError(f"{path}: unexpected category mapping")
    counts = np.zeros(3, dtype=int)
    for a in data["annotations"]:
        if a["image_id"] != image_id or a["category_id"] not in (1, 2, 3):
            raise ValueError(f"{path}: invalid annotation")
        counts[a["category_id"] - 1] += 1
    return counts

def records(root, events):
    for path in sorted((root / "target_instance_level").glob("*" + SUFFIX)):
        sample = path.name.removesuffix(SUFFIX)
        if event_name(sample) in events:
            yield sample, read_counts(path)

def summarize_bands(bands):
    """Per-band statistics; intentionally discards spatial position."""
    features = []
    for band in bands:
        x = np.ma.asarray(band, dtype=float).compressed()
        x = x[np.isfinite(x)]
        if not len(x):
            raise ValueError("Image band has no valid pixels")
        features.extend([float(x.mean()), float(x.std()), *np.quantile(x,[.1,.5,.9])])
    return np.asarray(features, dtype=float)

def image_features(root, sample, modality):
    import rasterio
    from rasterio.enums import Resampling
    features = []
    if modality in ("optical", "both"):
        with rasterio.open(root / "pre-event" / f"{sample}_pre_disaster.tif") as src:
            if src.count < 3:
                raise ValueError("Need three optical bands")
            bands = src.read([1,2,3], out_shape=(3,128,128), masked=True,
                             resampling=Resampling.average)
            features.extend(summarize_bands(bands))
    if modality in ("sar", "both"):
        with rasterio.open(root / "post-event" / f"{sample}_post_disaster.tif") as src:
            band = src.read([1], out_shape=(1,128,128), masked=True,
                            resampling=Resampling.average)
            features.extend(summarize_bands(band))
    return features

def load_split(root, events, modality, limit=None):
    xs, ys, seen = [], [], Counter()
    missing = Counter()
    for sample, counts in records(root, events):
        event = event_name(sample)
        if counts.sum() == 0:
            continue
        if limit is not None and seen[event] >= limit:
            continue
        required = []
        if modality in ("optical", "both"):
            required.append(root / "pre-event" / f"{sample}_pre_disaster.tif")
        if modality in ("sar", "both"):
            required.append(root / "post-event" / f"{sample}_post_disaster.tif")
        if not all(p.is_file() for p in required):
            missing[event] += 1
            continue
        x = image_features(root, sample, modality)
        xs.append(x)
        ys.append(counts / counts.sum())
        seen[event] += 1
    if set(seen) != set(events):
        raise ValueError(f"Missing usable data for events {sorted(set(events)-set(seen))}; "
                         "check directory layout and image downloads.")
    return np.asarray(xs), np.asarray(ys), dict(seen), dict(missing)

def audit(root):
    result = {}
    for sample, counts in records(root, TRAIN_EVENTS | VALID_EVENTS):
        event = event_name(sample)
        entry = result.setdefault(event, {"tiles":0,"empty_tiles":0, "counts":[0,0,0]})
        entry["tiles"] += 1
        entry["empty_tiles"] += int(counts.sum() == 0)
        entry["counts"] = [a+int(b) for a,b in zip(entry["counts"],counts)]
    if not result:
        raise ValueError("No matching BRIGHT natural-disaster annotations found")
    return {"classes": list(CLASSES), "events": result}
