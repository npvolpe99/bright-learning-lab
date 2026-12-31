"""Expand only the training portion of the completed small-data exercise."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

from bright_lab.data import TRAIN_EVENTS, VALID_EVENTS, records
from bright_lab.sample import fetch

def complete_pair(root, name):
    return ((root / "pre-event" / f"{name}_pre_disaster.tif").is_file()
            and (root / "post-event" / f"{name}_post_disaster.tif").is_file())

def available(root, event):
    return [sample for sample, counts in records(root, {event}) if counts.sum()]

def plan(root, target, seed):
    rng = random.Random(seed)
    choices = []
    for event in sorted(TRAIN_EVENTS):
        eligible = available(root, event)
        present = [s for s in eligible if complete_pair(root, s)]
        remaining = [s for s in eligible if s not in present]
        needed = target - len(present)
        if needed < 0:
            raise ValueError(f"{event} already has more than {target} pairs")
        if len(remaining) < needed:
            raise ValueError(f"Not enough labeled pairs for {event}")
        choices.extend(rng.sample(remaining, needed))
        print(f"{event}: {len(present)} existing, {needed} additional, {target} target")
    return choices

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/BRIGHT"))
    parser.add_argument("--target", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if not 8 <= a.target <= 20:
        parser.error("target must be 8–20 pairs per training event")
    val_before = {s for e in VALID_EVENTS for s in available(a.data,e)
                  if complete_pair(a.data,s)}
    if len(val_before) != 8:
        raise ValueError(f"Expected the original eight validation pairs, found {len(val_before)}")
    choices = plan(a.data,a.target,a.seed)
    if not a.dry_run and choices:
        jobs = [(arc, choices[i::3]) for arc in ("pre-event","post-event") for i in range(3)]
        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(lambda job: fetch(a.data,*job), jobs))
        val_after = {s for e in VALID_EVENTS for s in available(a.data,e)
                     if complete_pair(a.data,s)}
        if val_after != val_before:
            raise RuntimeError("Validation set changed")
        for e in TRAIN_EVENTS:
            if sum(complete_pair(a.data,s) for s in available(a.data,e)) != a.target:
                raise RuntimeError(f"Unexpected training pair count for {e}")
    print(f"Validation held fixed: {len(val_before)} pairs")
    if a.dry_run:
        print(f"Dry run: {len(choices)} additional training pairs planned.")
    else:
        print(f"Ready: {a.target*len(TRAIN_EVENTS)} training pairs, {len(val_before)} validation pairs.")

if __name__ == "__main__":
    main()
