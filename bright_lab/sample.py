"""Fetch a reproducible, small subset from public BRIGHT natural-disaster archives.

Run the annotation extraction first. This optional convenience uses HTTP range
requests, so the entire multi-gigabyte imagery archives need not be downloaded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import random
import shutil

from bright_lab.data import records, TRAIN_EVENTS, VALID_EVENTS

def select(root, per_event, seed):
    rng = random.Random(seed)
    chosen = []
    for event in sorted(TRAIN_EVENTS | VALID_EVENTS):
        eligible = [sample for sample, counts in records(root, {event}) if counts.sum()]
        if len(eligible) < per_event:
            raise ValueError(f"Need {per_event} labeled nonempty tiles from {event}; found {len(eligible)}")
        chosen.extend(rng.sample(eligible, per_event))
    return chosen

def fetch(root, arc, samples):
    from remotezip import RemoteZip
    suffix = "_pre_disaster.tif" if arc == "pre-event" else "_post_disaster.tif"
    base = root / arc
    base.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/Kullervo/BRIGHT/resolve/main/{arc}.zip"
    pending = [sample for sample in samples if not (base / (sample + suffix)).is_file()]
    if not pending:
        print(f"{arc}: {len(samples)} tiles already present", flush=True)
        return
    with RemoteZip(url) as archive:
        names = {PurePosixPath(p).name: p for p in archive.namelist()}
        for sample in pending:
            name = sample + suffix
            destination = base / name
            if destination.exists():
                continue
            if name not in names:
                raise FileNotFoundError(f"Missing {name} in official archive")
            part = destination.with_suffix(".part")
            try:
                with archive.open(names[name]) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                part.replace(destination)
            except BaseException:
                part.unlink(missing_ok=True)
                raise
    print(f"{arc}: {len(samples)} tiles ready", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/BRIGHT"))
    parser.add_argument("--per-event",type=int,default=8)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if not 1 <= args.per_event <= 20:
        parser.error("per-event must be between 1 and 20 for this small exercise")
    chosen=select(args.data,args.per_event,args.seed)
    print(f"Selected {len(chosen)} tiles; fetching matching optical/SAR images",flush=True)
    jobs = [(arc,chosen[i::3]) for arc in ("pre-event","post-event") for i in range(3)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda job:fetch(args.data,*job),jobs))

if __name__ == "__main__":
    main()
