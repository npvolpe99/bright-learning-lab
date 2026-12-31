"""Train a small MLP to estimate overall damage-class proportions per tile."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from bright_lab.data import TRAIN_EVENTS, VALID_EVENTS, load_split, audit

def proportions(x):
    x = np.clip(x, 0, None)
    totals = x.sum(axis=1, keepdims=True)
    return np.divide(x, totals, out=np.full_like(x, 1/3), where=totals > 0)

def metrics(y, p):
    return {"mean_absolute_error": float(np.abs(y-p).mean()),
            "per_class_mae": np.abs(y-p).mean(axis=0).tolist(),
            "dominant_class_accuracy": float((y.argmax(axis=1) == p.argmax(axis=1)).mean())}

def train(xtr, ytr, xval, yval, epochs, seed, checkpoint=None):
    # Fit preprocessing on training data ONLY.
    scale = StandardScaler().fit(xtr)
    xtr, xval = scale.transform(xtr), scale.transform(xval)
    model = MLPRegressor(hidden_layer_sizes=(32,16), learning_rate_init=.003,
                         random_state=seed, batch_size=min(32,len(xtr)))
    history = []
    for epoch in range(1, epochs+1):
        model.partial_fit(xtr, ytr)
        train_pred = proportions(model.predict(xtr))
        val_pred = proportions(model.predict(xval))
        row = {"epoch":epoch,"loss":float(model.loss_),
               "train":metrics(ytr,train_pred),"validation":metrics(yval,val_pred)}
        history.append(row)
        print(f"epoch {epoch:03d} loss={row['loss']:.4f} "
              f"train MAE={row['train']['mean_absolute_error']:.4f} "
              f"val MAE={row['validation']['mean_absolute_error']:.4f}")
    if checkpoint is not None:
        import joblib
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler":scale, "model":model}, checkpoint)
    baseline = np.repeat(ytr.mean(axis=0)[None,:], len(yval), axis=0)
    return {"history":history, "mean_baseline":metrics(yval, baseline),
            "final_validation":history[-1]["validation"]}

def synthetic(seed):
    """Artificial features and labels, solely to prove the training loop works."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(240,20))
    logits = x[:,:3] * 2
    z = np.exp(logits-logits.max(axis=1,keepdims=True))
    y = z / z.sum(axis=1,keepdims=True)
    return x[:180],y[:180],x[180:],y[180:]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/BRIGHT"))
    parser.add_argument("--modality",choices=["optical","sar","both"],default="both")
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--limit-per-event",type=int)
    parser.add_argument("--output",type=Path,default=Path("runs/metrics.json"))
    parser.add_argument("--checkpoint",type=Path, help="Optional local model checkpoint")
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or (args.limit_per_event is not None and args.limit_per_event < 1):
        parser.error("epochs and limit-per-event must be positive")
    if args.audit:
        print(json.dumps(audit(args.data),indent=2))
        return
    if args.demo:
        xtr,ytr,xval,yval = synthetic(args.seed)
        meta = {"dataset":"synthetic smoke test; not BRIGHT performance"}
    else:
        xtr,ytr,tr,missing_tr = load_split(args.data,TRAIN_EVENTS,args.modality,args.limit_per_event)
        xval,yval,va,missing_va = load_split(args.data,VALID_EVENTS,args.modality,args.limit_per_event)
        meta = {"dataset":"BRIGHT natural disaster subset","train_event_tiles":tr,
                "validation_event_tiles":va,"missing_train_images":missing_tr,
                "missing_validation_images":missing_va,"modality":args.modality,
                "limit_per_event":args.limit_per_event}
    result = {"metadata":meta,"seed":args.seed,"epochs":args.epochs,
              **train(xtr,ytr,xval,yval,args.epochs,args.seed, args.checkpoint)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print("Saved",args.output)
    print(json.dumps({"baseline":result["mean_baseline"],"model":result["final_validation"]},indent=2))

if __name__ == "__main__":
    main()
