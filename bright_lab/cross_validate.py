"""Rotate held-out natural-disaster events to study aggregate model generalization."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
from bright_lab.data import TRAIN_EVENTS, VALID_EVENTS, records, image_features
from bright_lab.train import train
from bright_lab.expand import complete_pair

def collect(root, per_event, seed, modality):
    """Choose the same equal-size set of complete, nonempty pairs per event."""
    rng = random.Random(seed)
    groups = {}
    for event in sorted(TRAIN_EVENTS | VALID_EVENTS):
        eligible = [(s, c) for s,c in records(root,{event})
                    if c.sum() and complete_pair(root,s)]
        if len(eligible) < per_event:
            raise ValueError(f"{event}: need {per_event} complete pairs, found {len(eligible)}")
        selected = rng.sample(eligible, per_event)
        features = [image_features(root,s,modality) for s,_ in selected]
        proportions = [c/c.sum() for _,c in selected]
        groups[event] = (np.asarray(features),np.asarray(proportions))
    return groups

def evaluate(groups, epochs, seed):
    """Train a fresh model in each fold; held-out labels never fit the model."""
    results = {}
    for held_out in sorted(groups):
        others = [g for g in sorted(groups) if g != held_out]
        xtrain = np.vstack([groups[g][0] for g in others])
        ytrain = np.vstack([groups[g][1] for g in others])
        xval,yval = groups[held_out]
        print(f"\nHeld-out event: {held_out} ({len(xtrain)} train / {len(xval)} validation)")
        results[held_out] = train(xtrain,ytrain,xval,yval,epochs,seed)
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/BRIGHT"))
    p.add_argument("--per-event",type=int,default=8)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--modality",choices=["optical","sar","both"],default="both")
    p.add_argument("--output",type=Path,default=Path("runs/cross-validation.json"))
    a=p.parse_args()
    if a.epochs < 1 or not 1 <= a.per_event <= 8:
        p.error("epochs must be positive and per-event must be 1–8")
    groups=collect(a.data,a.per_event,a.seed,a.modality)
    folds=evaluate(groups,a.epochs,a.seed)
    print("\nHeld-out event                 Model MAE   Baseline MAE")
    for event,d in folds.items():
        print(f"{event:29s}  {100*d['final_validation']['mean_absolute_error']:8.2f}%   "
              f"{100*d['mean_baseline']['mean_absolute_error']:10.2f}%")
    model_mean=float(np.mean([d["final_validation"]["mean_absolute_error"] for d in folds.values()]))
    baseline_mean=float(np.mean([d["mean_baseline"]["mean_absolute_error"] for d in folds.values()]))
    print(f"Mean across four events: model={100*model_mean:.2f}% baseline={100*baseline_mean:.2f}%")
    result={"dataset":"BRIGHT historical natural-disaster subset","modality":a.modality,
            "tiles_per_event":a.per_event,"epochs":a.epochs,"seed":a.seed,
            "folds":folds,"mean_model_mae":model_mean,"mean_baseline_mae":baseline_mean}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2))
    print("Saved",a.output)

if __name__=="__main__":
    main()
