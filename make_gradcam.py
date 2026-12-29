# -*- coding: utf-8 -*-
"""
Grad-CAM figure for the building-bias check (Figure 6 of the paper).

The experiment did not save model weights (SAVE_FOLD_WEIGHTS=False), so this script retrains the six
models only for test fold 7, which contains all three images shown in the figure. Settings are those of
CONFIG in train_eval_cv.py; the learning rate of each model is not searched again but read from the
experiment (results/checkpoint_lr_selection.csv), and the seed is the same (BASE_SEED + fold - 1).

Whether the retrained models match the experiment is checked by comparing their predictions for the 40
test images of fold 7 with the experiment's out-of-fold predictions (reproduction_check.csv). GPU
non-determinism can make them differ slightly. For the figure in the paper, 39-40 of 40 predictions agreed
for every model and the predictions for the three images were identical (results/gradcam/).

train_eval_cv.py must be in the same folder.

Usage (from this folder):
  1) quick test (a few minutes, figure not meaningful):
       python make_gradcam.py --data data/HBIM_Timber_Damage_Dataset/images --dry-run
  2) full run (retrains 6 models for one fold; about 15-30 min on a workstation GPU):
       python make_gradcam.py --data data/HBIM_Timber_Damage_Dataset/images
     outputs in results/gradcam/:
       fig_gradcam_fold7.png / .pdf   figure (6.27 in wide, as in the paper)
       cams_fold7.npz                 Grad-CAM maps and probabilities (to redraw the figure)
       reproduction_check.csv         agreement with the experiment per model
       target_predictions.csv         predicted class and probability for the three images
       weights/<model>_fold7.pt       retrained weights (reused if the script is run again)
  3) redraw the figure only from cams_fold7.npz (no GPU needed):
       python make_gradcam.py --figure-only
"""
import argparse
import copy
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# images in the figure: all in test fold 7, all from DAS_EDD (the only building with Crack images)
TARGETS = [
    ("DAS_EDD_VIS_SEG_01009_CRACK.png", "Crack"),
    ("DAS_EDD_VIS_SEG_01014_CRUSHING.png", "Crushing\n(error)"),
    ("DAS_EDD_VIS_SEG_01012_CRUSHING.png", "Crushing"),
]
FOLD = 7
DISPLAY = {"CRACK": "Crack", "CRUSHING": "Crushing", "DAMAGE": "Damage", "DEFORMATION": "Deformation",
           "DISCOLORATION": "Discoloration", "INSECTBOREHOLES": "Insectboreholes",
           "JOINTSEPARATION": "Jointseparation", "TILTING": "Tilting"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def selected_lrs(results_dir, models, fold):
    import pandas as pd
    path = os.path.join(results_dir, "checkpoint_lr_selection.csv")
    df = pd.read_csv(path)
    df = df[(df.get("Run", "main") == "main") & (df.Fold == fold) & (df.Repeat == 1)]
    out = {}
    for m in models:
        g = df[df.Model == m]
        if g.empty:
            raise SystemExit(f"[Error] {path} has no record of fold {fold} for {m}.")
        out[m] = float(g.loc[g.best_val_loss.idxmin(), "LR"])
    fpath = os.path.join(results_dir, "checkpoint_folds.csv")
    if os.path.exists(fpath):                                          # cross-check
        fd = pd.read_csv(fpath)
        for m in models:
            r = fd[(fd.Model == m) & (fd.Fold == fold) & (fd.Repeat == 1)]
            if len(r) and abs(float(r.Selected_LR.iloc[0]) - out[m]) > 1e-12:
                raise SystemExit(f"[Error] {m}: lr_selection ({out[m]}) differs from Selected_LR in folds ({r.Selected_LR.iloc[0]}).")
    return out


def original_preds(results_dir, fold):
    import pandas as pd
    for name in ("checkpoint_preds.csv", "oof_predictions.csv"):
        p = os.path.join(results_dir, name)
        if os.path.exists(p):
            d = pd.read_csv(p)
            return d[(d.get("Run", "main") == "main") & (d.Test_Fold == fold) & (d.Repeat == 1)]
    raise SystemExit(f"[Error] {results_dir} contains neither checkpoint_preds.csv nor oof_predictions.csv.")


def content_box(size_wh, S):
    """Area (x0, y0, x1, y1) of the image inside the 384x384 letterbox."""
    w, h = size_wh
    s = S / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    x0, y0 = (S - nw) // 2, (S - nh) // 2
    return x0, y0, x0 + nw, y0 + nh


def compute(args):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    import train_eval_cv as T

    cfg = copy.deepcopy(T.CONFIG)
    cfg["DATA_DIR"] = args.data
    if args.dry_run:
        cfg.update(EPOCHS=2, WARMUP_EPOCHS=1, PATIENCE=1, BATCH_SIZE=4)
    models = args.models
    os.makedirs(os.path.join(args.out, "weights"), exist_ok=True)

    log(f"device {T.DEVICE} | data {args.data}")
    cache = T.CachedImages(cfg["DATA_DIR"], cfg["CACHE_MAX_SIDE"])
    splits = T.make_splits(cache.targets, cfg["NUM_FOLDS"], cfg["BASE_SEED"])
    tr, va, te = splits[FOLD - 1]
    test_files = {cache.file_name(int(i)) for i in te}

    orig = original_preds(args.results, FOLD)
    if set(orig.File_Name.unique()) != test_files:
        raise SystemExit("[Error] The test images of the rebuilt fold 7 differ from the experiment. Check that --data is the images folder of the published dataset and that no file was renamed.")
    name_to_idx = {cache.file_name(int(i)): int(i) for i in te}
    for fn, _ in TARGETS:
        if fn not in name_to_idx:
            raise SystemExit(f"[Error] {fn} is not in test fold 7.")
    log(f"Fold {FOLD} split checked: train {len(tr)}, validation {len(va)}, test {len(te)} (same as the experiment)")

    lrs = selected_lrs(args.results, models, FOLD)
    log("Selected learning rates: " + ", ".join(f"{m} {lr:.0e}" for m, lr in lrs.items()))

    seed = cfg["BASE_SEED"] + (FOLD - 1)                              # same seed rule as run_model
    S = cfg["IMAGE_SIZE"]
    tidx = [name_to_idx[fn] for fn, _ in TARGETS]
    cams, probs, repro, tpreds = {}, {}, [], []
    for m in models:
        mean, std = T.model_norm(m)
        tf_tr = T.build_transforms(cfg, mean, std, True)
        tf_ev = T.build_transforms(cfg, mean, std, False)
        train_ds, val_ds, test_ds = T.SubsetT(cache, tr, tf_tr), T.SubsetT(cache, va, tf_ev), T.SubsetT(cache, te, tf_ev)
        wpath = os.path.join(args.out, "weights", f"{m.replace('/', '_')}_fold{FOLD}{'_dry' if args.dry_run else ''}.pt")
        if os.path.exists(wpath):
            log(f"{m}: using saved weights ({wpath})")
            model = T.build_model(m, len(cache.classes), pretrained=False).to(T.DEVICE)
            model.load_state_dict(torch.load(wpath, map_location=T.DEVICE))
        else:
            log(f"{m}: training (LR {lrs[m]:.0e})")
            t0 = time.time()
            tag = dict(Run="gradcam", Model=m, Repeat=1, Fold=FOLD)
            model, info = T.train_one(m, lrs[m], train_ds, val_ds, cfg, seed, tag, [])
            torch.save(model.state_dict(), wpath)
            log(f"{m}: done ({(time.time() - t0) / 60:.1f} min, best epoch {info['best_epoch']})")

        # reproduction check: compare predictions for the 40 test images with the experiment
        tlog, ty, ti = T.predict_logits(model, T.make_loader(test_ds, cfg, False, seed))
        pred = F.softmax(tlog, 1).argmax(1).numpy()
        new = {cache.file_name(int(i)): cache.classes[int(p)] for i, p in zip(ti, pred)}
        o = orig[orig.Model == m].set_index("File_Name").Pred_Class
        agree = int(sum(new[f] == o[f] for f in o.index))
        acc_new = float(np.mean([new[f] == cache.classes[int(cache.targets[name_to_idx[f]])] for f in new]))
        acc_old = float(orig[orig.Model == m].Correct.mean())
        repro.append(dict(Model=m, LR=lrs[m], Agree=f"{agree}/{len(o)}", Test_Acc_Original=round(100 * acc_old, 1),
                          Test_Acc_Retrained=round(100 * acc_new, 1)))
        log(f"{m}: agreement with the experiment {agree}/{len(o)} | accuracy original {100 * acc_old:.1f}% -> retrained {100 * acc_new:.1f}%")

        # Grad-CAM of the target images (for the predicted class)
        x = torch.stack([test_ds.transform(cache.images[i]) for i in tidx])
        cam, pr = T.gradcam_maps(model, m, x)
        with torch.no_grad():
            p = F.softmax(model(x.to(T.DEVICE)).float(), 1).cpu().numpy()
        cams[m], probs[m] = cam, p
        for k, (fn, _) in enumerate(TARGETS):
            pc = cache.classes[int(pr[k])]
            tpreds.append(dict(Model=m, File_Name=fn, Pred_Retrained=pc, Prob_Retrained=round(100 * float(p[k].max()), 1),
                               Pred_Original=o.get(fn, ""), Same=pc == o.get(fn, "")))
        del model
        if T.DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # images for display (letterboxed, before normalisation)
    lb = T.Letterbox(S, T.IMAGENET_MEAN)
    imgs = np.stack([np.asarray(lb(cache.images[i])) for i in tidx])
    boxes = np.array([content_box(cache.images[i].size, S) for i in tidx])
    np.savez_compressed(os.path.join(args.out, "cams_fold7.npz"), models=np.array(models), images=imgs, boxes=boxes,
                        files=np.array([f for f, _ in TARGETS]), classes=np.array(cache.classes),
                        **{f"cam_{i}": cams[m] for i, m in enumerate(models)},
                        **{f"prob_{i}": probs[m] for i, m in enumerate(models)})
    pd.DataFrame(repro).to_csv(os.path.join(args.out, "reproduction_check.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(tpreds).to_csv(os.path.join(args.out, "target_predictions.csv"), index=False, encoding="utf-8-sig")
    print("\nReproduction check\n" + pd.DataFrame(repro).to_string(index=False))
    print("\nPredictions for the target images\n" + pd.DataFrame(tpreds).to_string(index=False))


def draw(args):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colormaps

    z = np.load(os.path.join(args.out, "cams_fold7.npz"), allow_pickle=False)
    models = [str(m) for m in z["models"]]
    classes = [str(c) for c in z["classes"]]
    imgs, boxes = z["images"], z["boxes"]
    n_r, n_c = len(TARGETS), len(models) + 1
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    W = args.width                                                     # figure width (in)
    L, R, CB = 0.6, 0.48, 0.07                                        # space for row titles (left) and colour bar (right), in inches
    wsp = 0.07
    cell_w = (W - L - R - CB - wsp * n_c) / n_c
    cell_h = cell_w * 0.75
    top_pad, row_pad, bot_pad = 0.3, 0.32, 0.06
    H = top_pad + n_r * cell_h + (n_r - 1) * row_pad + row_pad + bot_pad
    fig = plt.figure(figsize=(W, H))

    def axes_at(r, c):
        x = L + c * (cell_w + wsp)
        y = H - top_pad - (r + 1) * cell_h - r * row_pad
        return fig.add_axes([x / W, y / H, cell_w / W, cell_h / H])
    cmap = colormaps["inferno"]
    for r in range(n_r):
        x0, y0, x1, y1 = boxes[r]
        base = imgs[r][y0:y1, x0:x1] / 255.0
        for c in range(n_c):
            ax = axes_at(r, c)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.imshow(base)
                ax.text(-0.06, 0.5, TARGETS[r][1], transform=ax.transAxes, ha="right", va="center", fontsize=6.5)
                if r == 0:
                    ax.set_title("Image", fontsize=6.3, pad=3)
                continue
            m = models[c - 1]
            cam = z[f"cam_{c - 1}"][r][y0:y1, x0:x1]
            heat = cmap(cam)[..., :3]
            ax.imshow(0.5 * base + 0.5 * heat)
            p = z[f"prob_{c - 1}"][r]
            k = int(p.argmax())
            ax.set_xlabel(f"{DISPLAY.get(classes[k], classes[k])}\n{100 * p[k]:.0f}%", fontsize=6.5, labelpad=1.5)
            if r == 0:
                ax.set_title(m, fontsize=6.3, pad=3)
    y_lo = H - top_pad - n_r * cell_h - (n_r - 1) * row_pad
    cax = fig.add_axes([(W - R - CB + 0.04) / W, y_lo / H, 0.07 / W, (H - top_pad - y_lo) / H])
    sm = cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"], fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Grad-CAM (normalised)", fontsize=6.5, labelpad=2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_gradcam_fold7.{ext}"), dpi=400 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    log(f"Figure saved: {os.path.join(args.out, 'fig_gradcam_fold7.png')}")


def main():
    ap = argparse.ArgumentParser(description="Retrain test fold 7 and draw the Grad-CAM figure (Figure 6)")
    ap.add_argument("--data", default="data/HBIM_Timber_Damage_Dataset/images", help="image folder with the 8 damage-type folders")
    ap.add_argument("--results", default="results", help="results folder (checkpoint_lr_selection.csv, checkpoint_folds.csv, oof_predictions.csv)")
    ap.add_argument("--out", default=None, help="output folder (default: <results>/gradcam)")
    ap.add_argument("--models", nargs="+", default=["ResNet-50", "DenseNet-121", "EfficientNet-B4",
                                                    "ConvNeXt-Base", "ViT-B/16", "Swin-B"])
    ap.add_argument("--dry-run", action="store_true", help="2-epoch quick test (figure not meaningful)")
    ap.add_argument("--width", type=float, default=6.27, help="figure width in inches (paper: 6.27)")
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from cams_fold7.npz only")
    args = ap.parse_args()
    args.out = args.out or os.path.join(args.results, "gradcam" + ("_dryrun" if args.dry_run else ""))
    os.makedirs(args.out, exist_ok=True)
    if not args.figure_only:
        compute(args)
    draw(args)


if __name__ == "__main__":
    main()