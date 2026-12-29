# -*- coding: utf-8 -*-
"""
Draws Figures 2-5 of the paper and computes the agreement statistics quoted in Technical Validation.

Usage:  python make_paper_figures.py <results folder> [<image folder>]
        e.g. python make_paper_figures.py results data/HBIM_Timber_Damage_Dataset/images

Reads <results>/oof_predictions.csv, training_history.csv and checkpoint_folds.csv and writes
<results>/paper_assets/:
  Fig2_early_stopping_fold7.png   validation loss and accuracy per epoch, test fold 7
  Fig3_sample_grid.png            example images (needs the image folder)
  Fig4_class_f1.png               F1-score by model and damage type
  Fig5_pooled_confusion.png       confusion matrix pooled over the six models
  agreement_statistics.txt        Cohen's kappa, Fleiss' kappa, joint agreement, pooled errors, accuracy by source

Figure 1 is a drawn diagram; Figure 6 is made by make_gradcam.py.
"""
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

CLASSES = ["CRACK", "CRUSHING", "DAMAGE", "DEFORMATION", "DISCOLORATION",
           "INSECTBOREHOLES", "JOINTSEPARATION", "TILTING"]
NAMES = [c.capitalize() for c in CLASSES]
MODELS = ["ResNet-50", "DenseNet-121", "EfficientNet-B4", "ConvNeXt-Base", "ViT-B/16", "Swin-B"]
COLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
CURVE_FOLD = 7
DPI = 400
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def fleiss_kappa(labels):
    """labels: images x raters array of class indices."""
    n_img, n_rater = labels.shape
    counts = np.stack([(labels == k).sum(1) for k in range(len(CLASSES))], axis=1)
    p_img = ((counts ** 2).sum(1) - n_rater) / (n_rater * (n_rater - 1))
    p_cat = counts.sum(0) / (n_img * n_rater)
    p_exp = (p_cat ** 2).sum()
    return (p_img.mean() - p_exp) / (1 - p_exp)


def load_predictions(res):
    d = pd.read_csv(os.path.join(res, "oof_predictions.csv"))
    d = d[(d.Run == "main") & (d.Repeat == 1)]
    pred = d.pivot(index="File_Name", columns="Model", values="Pred_Class")[MODELS]
    true = d.drop_duplicates("File_Name").set_index("File_Name").True_Class.loc[pred.index]
    return d, true, pred


def agreement(d, true, pred):
    lines = []
    ok = pred.eq(true, axis=0)
    label_k = [cohen_kappa_score(true, pred[m]) for m in MODELS]
    pair_k = [cohen_kappa_score(pred[a], pred[b]) for a, b in itertools.combinations(MODELS, 2)]
    codes = pred.apply(lambda s: s.map(CLASSES.index)).to_numpy()
    n = len(true)
    lines.append("Cohen's kappa, model vs expert label: " + ", ".join(f"{m} {k:.3f}" for m, k in zip(MODELS, label_k)))
    lines.append(f"Cohen's kappa between models: {min(pair_k):.3f}-{max(pair_k):.3f}")
    lines.append(f"Fleiss' kappa among models: {fleiss_kappa(codes):.3f}")
    n_ok = ok.sum(axis=1)
    lines.append(f"Expert label predicted by all six models: {(n_ok == 6).sum()}/{n}; by at least four: {(n_ok >= 4).sum()}/{n}")
    lines.append("Misclassified by all six models: " + ", ".join(n_ok.index[n_ok == 0]))
    cm = sum(confusion_matrix(true, pred[m], labels=CLASSES) for m in MODELS)
    off = cm - np.diag(np.diag(cm))
    joint = [CLASSES.index(c) for c in ("CRUSHING", "DAMAGE", "JOINTSEPARATION")]
    geo = [CLASSES.index(c) for c in ("DEFORMATION", "TILTING")]
    lines.append(f"Pooled errors: {off.sum()}; among Crushing, Damage and Jointseparation {off[np.ix_(joint, joint)].sum()}; "
                 f"between Deformation and Tilting {off[np.ix_(geo, geo)].sum()}")
    src = d.groupby("Site").Correct.agg(["mean", "count"])
    lines.append("Mean accuracy by source: " + ", ".join(f"{s} {100 * r['mean']:.1f}% ({int(r['count'] / len(MODELS))} images)"
                                                         for s, r in src.iterrows()))
    return lines, cm


def fig2(res, out):
    h = pd.read_csv(os.path.join(res, "training_history.csv"))
    f = pd.read_csv(os.path.join(res, "checkpoint_folds.csv"))
    h = h[(h.Run == "main") & (h.Repeat == 1) & (h.Fold == CURVE_FOLD)]
    f = f[(f.Run == "main") & (f.Repeat == 1) & (f.Fold == CURVE_FOLD)].set_index("Model")
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 3.2))
    for m, col in zip(MODELS, COLORS):
        g = h[(h.Model == m) & np.isclose(h.LR_Candidate, f.loc[m, "Selected_LR"])].sort_values("Epoch")
        best, last = int(f.loc[m, "Best_Epoch"]), int(g.Epoch.max())
        for ax, y in zip(axes, ("Val_Loss", "Val_Acc")):
            v = g.set_index("Epoch")[y]
            ax.plot(v.index, v.values, color=col, lw=1.1, label=m)
            ax.plot(best, v[best], "o", color=col, ms=5, mec="white", mew=.6, zorder=5)
            ax.plot(last, v[last], "|", color=col, ms=9, mew=1.3, zorder=4)
    for ax, lab, tag in zip(axes, ("Validation loss", "Validation accuracy (%)"), "ab"):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(tag, loc="left", fontweight="bold", x=-.2)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="#555555", marker=k, ls="", ms=s) for k, s in (("o", 5), ("|", 8))]
    labels += ["Selected epoch (lowest validation loss)", "Training stopped (15 epochs later)"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, .16, 1, 1))
    fig.savefig(os.path.join(out, "Fig2_early_stopping_fold7.png"), dpi=DPI)
    plt.close(fig)


def fig3(d, pred, true, images, out):
    """Two images per type with the highest mean probability for the correct type among those all models classify correctly.
    Probabilities in oof_predictions.csv are after temperature scaling."""
    from PIL import Image
    prob = d.assign(P=[r[f"P_{r['True_Class']}"] for _, r in d.iterrows()]).groupby("File_Name").P.mean()
    all_ok = pred.eq(true, axis=0).all(axis=1)
    fig, axes = plt.subplots(4, 4, figsize=(3.5, 3.35))
    for k, c in enumerate(CLASSES):
        files = prob[(true == c) & all_ok].sort_values(ascending=False).index[:2]
        pair = axes[k // 2, 2 * (k % 2):2 * (k % 2) + 2]
        for ax in pair:
            ax.axis("off")
        for ax, fn in zip(pair, files):
            with Image.open(os.path.join(images, c, fn)) as im:
                im = im.convert("RGB")
                im.thumbnail((800, 800))
                ax.imshow(im)
        pair[0].text(1.03, 1.06, NAMES[k], transform=pair[0].transAxes, ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(0, 0, 1, .94, wspace=.06, hspace=.3)
    fig.savefig(os.path.join(out, "Fig3_sample_grid.png"), dpi=DPI)
    plt.close(fig)


def heatmap(values, fmt, xlabels, xlabel, ylabel, bar_label, vmin, vmax, path):
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    im = ax.imshow(values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        text = fmt(v)
        if text:
            ax.text(j, i, text, ha="center", va="center", fontsize=6.5,
                    color="white" if (v - vmin) / (vmax - vmin) > .75 else "#191919")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, location="top", label=bar_label, fraction=.04, pad=.08)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    images = sys.argv[2] if len(sys.argv) > 2 else None
    out = os.path.join(res, "paper_assets")
    os.makedirs(out, exist_ok=True)
    d, true, pred = load_predictions(res)
    lines, cm = agreement(d, true, pred)
    with open(os.path.join(out, "agreement_statistics.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig2(res, out)
    if images:
        fig3(d, pred, true, images, out)
    f1 = np.array([100 * f1_score(true, pred[m], labels=CLASSES, average=None) for m in MODELS]).T
    heatmap(f1, lambda v: f"{v:.1f}", MODELS, "Model", "Damage type", "F1-score (%)",
            min(80, np.floor(f1.min())), 100, os.path.join(out, "Fig4_class_f1.png"))
    heatmap(cm, lambda v: str(v) if v else "", NAMES, "Predicted type", "Expert label", "Number of predictions",
            0, cm.sum(1).max(), os.path.join(out, "Fig5_pooled_confusion.png"))
    print(f"[Done] {out}")


if __name__ == "__main__":
    main()
