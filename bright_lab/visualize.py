"""Visual explanation of the natural-disaster tile-proportion learning exercise."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import rasterio
from bright_lab.data import CLASSES, VALID_EVENTS, records, image_features
from bright_lab.train import proportions

def display_scale(array):
    """Contrast stretch for human visualization, not the model preprocessing."""
    array = np.ma.asarray(array, dtype=float)
    values = array.compressed()
    values = values[np.isfinite(values)]
    if not len(values):
        return np.zeros(array.shape)
    lo, hi = np.percentile(values, [2, 98])
    return np.clip((array.filled(lo) - lo) / max(hi - lo, 1e-9), 0, 1)

def make_figure(root, checkpoint, output, requested_sample=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    eligible = []
    for sample, counts in records(root, VALID_EVENTS):
        optical = root / "pre-event" / f"{sample}_pre_disaster.tif"
        radar = root / "post-event" / f"{sample}_post_disaster.tif"
        if counts.sum() and optical.is_file() and radar.is_file():
            eligible.append((sample, counts, optical, radar))
    eligible = [r for r in eligible if not requested_sample or r[0] == requested_sample]
    if not eligible:
        raise ValueError("No selected labeled validation tile with both images available")
    sample, counts, optical, radar = eligible[0]
    # Only load checkpoints you created yourself with the training script.
    checkpoint_data = joblib.load(checkpoint)
    scaler, model = checkpoint_data["scaler"], checkpoint_data["model"]
    features = np.asarray(image_features(root, sample, "both")).reshape(1, -1)
    scaled_features = scaler.transform(features)
    predicted = proportions(model.predict(scaled_features))[0]
    actual = counts / counts.sum()
    with rasterio.open(optical) as src:
        rgb = src.read([1,2,3], out_shape=(3,384,384), masked=True)
    with rasterio.open(radar) as src:
        sar = src.read(1, out_shape=(384,384), masked=True)
    rgb = np.stack([display_scale(band) for band in rgb], axis=-1)

    bg, ink, muted = "#F5F7FA", "#14243A", "#53657B"
    fig = plt.figure(figsize=(14,10), facecolor=bg)
    fig.text(.04,.952,"From satellite images to three numbers",fontsize=26,
             fontweight="bold",color=ink)
    fig.text(.04,.917,"BRIGHT learning lab • actual held-out natural-disaster image pair",
             fontsize=13,color=muted)
    grid = fig.add_gridspec(2,3,left=.04,right=.97,top=.86,bottom=.16,
                            height_ratios=[1.25,1],hspace=.37,wspace=.18)
    a,b,c = [fig.add_subplot(grid[0,i]) for i in range(3)]
    a.imshow(rgb); b.imshow(display_scale(sar),cmap="gray",vmin=0,vmax=1)
    for ax,title,sub in ((a,"1A. Optical image","Before the flood • RGB light"),
                         (b,"1B. Radar image","After the flood • radar backscatter")):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=15,color=ink,pad=12)
        ax.set_xlabel(sub,fontsize=11,color=muted)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
    c.set_title("3. Output vs. actual labels",loc="left",fontweight="bold",
                fontsize=15,color=ink,pad=12)
    x=np.arange(3);w=.35
    p=c.bar(x-w/2,actual*100,w,color="#29A58D",label="Ground truth")
    q=c.bar(x+w/2,predicted*100,w,color="#DD7D35",label="Prediction")
    c.bar_label(p,fmt="%.0f%%",fontsize=10,padding=3)
    c.bar_label(q,fmt="%.0f%%",fontsize=10,padding=3)
    c.set_xticks(x,list(CLASSES)); c.set_ylim(0,118); c.set_yticks(range(0,101,25))
    c.set_ylabel("% of labeled buildings");c.set_facecolor(bg)
    c.grid(axis="y",alpha=.18);c.set_axisbelow(True);c.legend(loc="upper center",frameon=False)
    for k in ("top","right"):c.spines[k].set_visible(False)
    d=fig.add_subplot(grid[1,:2]);d.axis("off")
    d.set_title("2. What the neural network actually receives",loc="left",
                fontsize=16,color=ink,fontweight="bold",pad=12)
    d.text(0,.91,"The images are reduced to 20 summary statistics, not passed through a vision backbone.",
           fontsize=12,color=muted,transform=d.transAxes)
    # Four channels of transformed values, exactly as fed to the MLP.
    for i,channel in enumerate(("Red", "Green", "Blue", "Radar")):
        d.text(.015,.68-i*.15,channel,fontsize=13,fontweight="bold",color=ink,transform=d.transAxes)
        for j,value in enumerate(scaled_features[0,i*5:(i+1)*5]):
            xx=.25+j*.15; yy=.70-i*.15
            d.add_patch(FancyBboxPatch((xx-.045,yy-.065),.13,.105,
                     boxstyle="round,pad=.01",facecolor="#E1E9F2",edgecolor="none",transform=d.transAxes))
            d.text(xx+.02,yy-.013,f"{value:+.1f}",ha="center",va="center",
                   fontsize=12,color=ink,transform=d.transAxes)
    for j,label in enumerate(("Mean","Std dev","10th pct","Median","90th pct")):
        d.text(.27+j*.15,.81,label,ha="center",fontsize=10,color=muted,transform=d.transAxes)
    d.text(0,.01,"Values standardized using the training data; they summarize intensity, not position or shape.",
           fontsize=11,color=muted,transform=d.transAxes)
    e=fig.add_subplot(grid[1,2]);e.axis("off")
    e.set_title("The model",loc="left",fontsize=16,color=ink,fontweight="bold",pad=12)
    e.text(.03,.91,"20 inputs → 32 → 16 → 3 outputs",fontsize=13,color=ink,fontweight="bold",va="top",transform=e.transAxes)
    label_text=(f"Actual labels: {counts.sum()} buildings\n"
                f"Tile-average absolute error:\n{np.abs(actual-predicted).mean()*100:.1f} percentage points")
    e.text(.03,.72,label_text,fontsize=12,linespacing=1.45,va="top",color=muted,transform=e.transAxes)
    e.text(.03,.30,"It estimates the share of each class.\nIt does not identify or outline\nindividual buildings.",fontsize=12,va="top",
           color=ink,linespacing=1.5,transform=e.transAxes)
    fig.text(.04,.085,f"Example: {sample} • Display images contrast-stretched only for human viewing. "
             "Training uses the original summary-statistic pipeline.",fontsize=10,color=muted)
    fig.text(.04,.055,"Source: BRIGHT dataset (Chen et al., ESSD 2025; DOI 10.5194/essd-17-6217-2025). "
             "Optical: Maxar Open Data Program; SAR: BRIGHT open-data sources.",fontsize=9,color=muted)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=150,bbox_inches="tight",facecolor=bg)
    plt.close(fig)
    print(f"Saved {output} • actual {actual.round(3)} • predicted {predicted.round(3)}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/BRIGHT"))
    p.add_argument("--checkpoint",type=Path,default=Path("runs/real-both.joblib"))
    p.add_argument("--output",type=Path,default=Path("runs/visual-model.png"))
    p.add_argument("--sample",default=None)
    args=p.parse_args()
    make_figure(args.data,args.checkpoint,args.output,args.sample)

if __name__=="__main__":
    main()
