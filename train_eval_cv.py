# -*- coding: utf-8 -*-
"""
Baseline models for the damage classification dataset of bracket sets and other timber members
of Korean heritage buildings (HBIM timber damage classification).

Trains and evaluates six ImageNet-pretrained image classifiers (ResNet-50, DenseNet-121,
EfficientNet-B4, ConvNeXt-Base, ViT-B/16, Swin-B) with stratified 10-fold cross-validation.

  - Split: stratified 10-fold (seed 42). In iteration k, fold k is the test set, fold k+1 the
    validation set and the remaining 8 folds the training set. All models share the same split.
  - Learning rate: chosen in each fold from LR_GRID by validation loss; the test fold is used once.
  - Input: aspect-preserving letterbox to 384 x 384, normalised with each checkpoint's statistics.
  - Training: AdamW, warm-up + cosine schedule, label smoothing, FP16 autocast, gradient clipping,
    early stopping on validation loss. Validation and test in FP32.
  - Outputs (OUT_DIR): Excel workbook (summary, per-fold results, class metrics, confusion matrices,
    statistical tests, building-bias test, near-duplicate check, environment), out-of-fold
    predictions and training history.

Usually run through run_experiment.py, which checks the data folder first.
"""
import os
import sys
import copy
import json
import math
import time
import random
import platform
import itertools
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy import stats
import timm
from timm.data import resolve_data_config

warnings.filterwarnings("ignore", category=UserWarning)

# =====================================================================================
# 0. Settings
# =====================================================================================
CONFIG = dict(
    DATA_DIR=r"data/HBIM_Timber_Damage_Dataset/images",   # folder with the 8 class folders
    OUT_DIR=r"results",
    EXCEL_NAME="cv_results_6models.xlsx",

    IMAGE_SIZE=384,
    NUM_FOLDS=10,
    N_REPEATS=1,                      # number of repeats (split seeds 42, 43, ...); the paper used 1
    BATCH_SIZE=32,
    EPOCHS=100,
    WARMUP_EPOCHS=3,
    PATIENCE=15,
    LR_GRID=[5e-5, 1e-4, 3e-4, 1e-3], # chosen in each fold by validation loss (range widened after pilot runs hit both ends)
    WEIGHT_DECAY=1e-2,                # AdamW weight decay
    LABEL_SMOOTHING=0.1,
    GRAD_CLIP=1.0,

    # preprocessing and augmentation (main condition)
    RESIZE_MODE="letterbox",          # "letterbox" | "stretch"
    ROTATION_DEG=5,                   # small, to keep the tilt cue
    VFLIP_P=0.0,                      # no vertical flip: it can change the meaning of Tilting/Deformation
    HFLIP_P=0.5,
    TRANSLATE=0.05,
    SCALE=(0.95, 1.05),
    COLOR_JITTER=(0.15, 0.15, 0.10),

    MODELS=["ResNet-50", "DenseNet-121", "EfficientNet-B4", "ConvNeXt-Base", "ViT-B/16", "Swin-B"],

    GRADCAM=False,                    # off: no damage masks to quantify it (background bias is tested by site_shortcut_test)
    GRADCAM_MODELS=["Swin-B"],        # used only when GRADCAM=True
    SHORTCUT_SITE_SHARE=0.8,          # classes with at least this share from one building are tested for building shortcuts
    GRADCAM_REPEAT=0,
    GRADCAM_BATCH=4,
    SAVE_FOLD_WEIGHTS=False,          # True: save the weights of every fold (several GB per model)

    RUN_ABLATION=False,               # Swin-B preprocessing ablation (not in the paper; off)
    ABLATION_MODEL="Swin-B",
    ABLATION_LR=1e-4,

    CONF_THRESHOLDS=[0.5, 0.6, 0.7, 0.8, 0.9],
    DUP_HAMMING_MAX=6,                # report pairs within this dHash (64-bit) Hamming distance as near-duplicates

    NUM_WORKERS=0,                    # 0 recommended: images are cached in memory (avoids Windows spawn overhead)
    CACHE_MAX_SIDE=768,               # maximum long side (pixels) of cached images
    BASE_SEED=42,
    PRETRAINED=True,
    DRY_RUN=False,                    # tiny run for checking the code
)

TIMM_IDS = {
    "ResNet-50": "resnet50.a1_in1k",
    "DenseNet-121": "densenet121.ra_in1k",
    "EfficientNet-B4": "tf_efficientnet_b4.ns_jft_in1k",
    "ConvNeXt-Base": "convnext_base.fb_in22k_ft_in1k_384",
    "ViT-B/16": "vit_base_patch16_384.augreg_in21k_ft_in1k",
    "Swin-B": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
}
PRETRAIN_DATA = {
    "ResNet-50": "ImageNet-1K", "DenseNet-121": "ImageNet-1K",
    "EfficientNet-B4": "JFT-300M (Noisy Student) + ImageNet-1K",
    "ConvNeXt-Base": "ImageNet-22K -> ImageNet-1K", "ViT-B/16": "ImageNet-21K -> ImageNet-1K",
    "Swin-B": "ImageNet-22K -> ImageNet-1K",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_dry_run(cfg):
    cfg.update(NUM_FOLDS=3, N_REPEATS=1, EPOCHS=2, WARMUP_EPOCHS=1, PATIENCE=1, LR_GRID=[1e-4],
               BATCH_SIZE=2, GRADCAM_BATCH=1, ABLATION_LR=1e-4, CACHE_MAX_SIDE=400)


# =====================================================================================
# 1. Reproducibility
# =====================================================================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


# =====================================================================================
# 2. Data
# =====================================================================================
class Letterbox:
    """Resize the long side to size keeping the aspect ratio, and pad the rest with the fill colour."""

    def __init__(self, size, fill):
        self.size, self.fill = size, tuple(int(round(c * 255)) for c in fill)

    def __call__(self, img):
        w, h = img.size
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        img = img.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(img, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def build_transforms(cfg, mean, std, train, resize_mode=None, rotation=None, vflip=None):
    size = cfg["IMAGE_SIZE"]
    resize_mode = resize_mode or cfg["RESIZE_MODE"]
    rotation = cfg["ROTATION_DEG"] if rotation is None else rotation
    vflip = cfg["VFLIP_P"] if vflip is None else vflip
    fill_rgb = tuple(int(round(c * 255)) for c in IMAGENET_MEAN)
    t = [Letterbox(size, IMAGENET_MEAN) if resize_mode == "letterbox"
         else transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC)]
    if train:
        t.append(transforms.RandomHorizontalFlip(cfg["HFLIP_P"]))
        if vflip > 0:
            t.append(transforms.RandomVerticalFlip(vflip))
        t.append(transforms.RandomAffine(degrees=rotation, translate=(cfg["TRANSLATE"],) * 2,
                                         scale=cfg["SCALE"], fill=fill_rgb))
        b, c, s = cfg["COLOR_JITTER"]
        t.append(transforms.ColorJitter(brightness=b, contrast=c, saturation=s))
    t += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(t)


class CachedImages:
    """Decode all images once and keep them in memory (long side reduced to CACHE_MAX_SIDE, aspect ratio kept)."""

    def __init__(self, root, max_side):
        self.folder = datasets.ImageFolder(root)
        self.samples = self.folder.samples
        self.targets = np.array(self.folder.targets)
        self.classes = self.folder.classes
        self.images, self.orig_sizes = [], []
        for path, _ in self.samples:
            with Image.open(path) as im:
                im = im.convert("RGB")
                self.orig_sizes.append(im.size)
                w, h = im.size
                s = min(1.0, max_side / max(w, h))
                if s < 1.0:
                    im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
                self.images.append(im.copy())

    def file_name(self, i):
        return os.path.basename(self.samples[i][0])

    def site(self, i):
        parts = self.file_name(i).split("_")
        return "_".join(parts[:2]) if len(parts) >= 2 else "UNKNOWN"


class SubsetT(Dataset):
    def __init__(self, cache, indices, transform):
        self.cache, self.indices, self.transform = cache, np.asarray(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        return self.transform(self.cache.images[i]), int(self.cache.targets[i]), i


def make_loader(ds, cfg, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=cfg["BATCH_SIZE"], shuffle=shuffle, num_workers=cfg["NUM_WORKERS"],
                      pin_memory=(DEVICE.type == "cuda"), worker_init_fn=seed_worker, generator=g,
                      drop_last=False)


def make_splits(targets, k, seed):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = [te for _, te in skf.split(np.zeros(len(targets)), targets)]
    out = []
    for f in range(k):
        test_idx = folds[f]
        val_idx = folds[(f + 1) % k]
        train_idx = np.concatenate([folds[j] for j in range(k) if j not in (f, (f + 1) % k)])
        out.append((train_idx, val_idx, test_idx))
    return out


def dhash(img, size=8):
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def duplicate_report(cache, splits, max_ham):
    hashes = [dhash(im) for im in cache.images]
    fold_of = np.zeros(len(hashes), dtype=int)
    for f, (_, _, te) in enumerate(splits):
        fold_of[te] = f + 1
    rows = []
    for i, j in itertools.combinations(range(len(hashes)), 2):
        d = int(np.count_nonzero(hashes[i] != hashes[j]))
        if d <= max_ham:
            rows.append(dict(File_A=cache.file_name(i), File_B=cache.file_name(j), Hamming=d,
                             Class_A=cache.classes[cache.targets[i]], Class_B=cache.classes[cache.targets[j]],
                             Fold_A=fold_of[i], Fold_B=fold_of[j],
                             Cross_Fold=fold_of[i] != fold_of[j]))
    return pd.DataFrame(rows, columns=["File_A", "File_B", "Hamming", "Class_A", "Class_B",
                                       "Fold_A", "Fold_B", "Cross_Fold"])


# =====================================================================================
# 3. Models
# =====================================================================================
def build_model(name, num_classes, pretrained):
    return timm.create_model(TIMM_IDS[name], pretrained=pretrained, num_classes=num_classes)


def model_norm(name):
    m = timm.create_model(TIMM_IDS[name], pretrained=False, num_classes=8)
    dc = resolve_data_config({}, model=m)
    del m
    return tuple(dc["mean"]), tuple(dc["std"])


def param_groups(model, wd):
    decay, no_decay = [], []
    skip_kw = ("pos_embed", "cls_token", "relative_position_bias_table", "absolute_pos_embed")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or any(k in n for k in skip_kw) else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def gradcam_target(model, name):
    if name == "ResNet-50":
        return model.layer4[-1]
    if name == "DenseNet-121":
        return model.features[-1]
    if name == "EfficientNet-B4":
        return model.bn2
    if name == "ConvNeXt-Base":
        return model.stages[-1]
    if name == "ViT-B/16":
        return model.blocks[-1].norm1
    if name == "Swin-B":
        return model.layers[-1].blocks[-1].norm1
    raise ValueError(name)


# =====================================================================================
# 4. Training / evaluation
# =====================================================================================
def amp_ctx():
    return torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda"))


@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    logits, ys, idx = [], [], []
    for x, y, i in loader:
        logits.append(model(x.to(DEVICE, non_blocking=True)).float().cpu())
        ys.append(y)
        idx.append(i)
    return torch.cat(logits), torch.cat(ys), torch.cat(idx)


def train_one(name, lr, train_ds, val_ds, cfg, seed, tag, history):
    """Train with one learning rate; return the model at the lowest validation loss and its record."""
    seed_everything(seed)
    model = build_model(name, len(train_ds.cache.classes), cfg["PRETRAINED"]).to(DEVICE)
    opt = torch.optim.AdamW(param_groups(model, cfg["WEIGHT_DECAY"]), lr=lr)
    E, W = cfg["EPOCHS"], cfg["WARMUP_EPOCHS"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / W if e < W else 0.5 * (1 + math.cos(math.pi * (e - W) / max(1, E - W))))
    crit_train = nn.CrossEntropyLoss(label_smoothing=cfg["LABEL_SMOOTHING"])
    crit_val = nn.CrossEntropyLoss(label_smoothing=cfg["LABEL_SMOOTHING"])
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=(DEVICE.type == "cuda"))
    tl = make_loader(train_ds, cfg, True, seed)
    vl = make_loader(val_ds, cfg, False, seed)

    best = dict(loss=float("inf"), acc=0.0, epoch=0, state=None)
    wait, t_total = 0, 0.0
    for epoch in range(1, E + 1):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, n = 0.0, 0, 0
        cur_lr = opt.param_groups[0]["lr"]
        for x, y, _ in tl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                out = model(x)
                loss = crit_train(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["GRAD_CLIP"])
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item() * x.size(0)
            tr_correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
        sched.step()
        vlog, vy, _ = predict_logits(model, vl)                      # validation in FP32
        v_loss = crit_val(vlog, vy).item()
        v_acc = (vlog.argmax(1) == vy).float().mean().item()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        t_total += dt
        history.append(dict(tag, LR_Candidate=lr, Epoch=epoch, Epoch_Time_s=round(dt, 3), LR=cur_lr,
                            Train_Loss=round(tr_loss / n, 5), Train_Acc=round(100 * tr_correct / n, 2),
                            Val_Loss=round(v_loss, 5), Val_Acc=round(100 * v_acc, 2)))
        if v_loss < best["loss"] - 1e-4 or (abs(v_loss - best["loss"]) <= 1e-4 and v_acc > best["acc"]):
            best.update(loss=v_loss, acc=v_acc, epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            wait = 0
        else:
            wait += 1
            if wait >= cfg["PATIENCE"]:
                break
    model.load_state_dict(best["state"])
    return model, dict(best_val_loss=best["loss"], best_val_acc=best["acc"], best_epoch=best["epoch"],
                       epochs_run=epoch, train_time_s=t_total)


def fit_temperature(logits, y):
    """Fit temperature T on validation-fold logits (minimise NLL without label smoothing)."""
    if bool((logits.argmax(1) == y).all()):
        return 1.0   # all validation images correct: NLL keeps falling as T -> 0, so no meaningful T; no calibration
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.exp().item())
    return min(max(t, 0.05), 20.0)


def ece_score(probs, y, n_bins=15):
    conf, pred = probs.max(1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return ece


# =====================================================================================
# 5. Grad-CAM (model of each fold x test images of that fold)
# =====================================================================================
def disable_inplace(model):
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = False


def gradcam_maps(model, name, x):
    """x: [B,3,H,W] → (cam [B,H,W] 0–1, pred [B])"""
    model.eval()
    disable_inplace(model)
    layer = gradcam_target(model, name)
    acts, grads = [], []
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        x = x.detach().to(DEVICE).clone().requires_grad_(True)
        with torch.enable_grad():
            out = model(x).float()
            pred = out.argmax(1)
            model.zero_grad(set_to_none=True)
            out.gather(1, pred[:, None]).sum().backward()
    finally:
        h1.remove()
        h2.remove()
    a, g = acts[0].detach().float(), grads[0].detach().float()
    if a.ndim == 3:                                                   # ViT [B, N, C]
        npt = getattr(model, "num_prefix_tokens", 1)
        gh, gw = model.patch_embed.grid_size
        a = a[:, npt:, :].reshape(a.shape[0], gh, gw, -1).permute(0, 3, 1, 2)
        g = g[:, npt:, :].reshape(g.shape[0], gh, gw, -1).permute(0, 3, 1, 2)
    elif name == "Swin-B" and a.ndim == 4:                            # timm Swin: [B, H, W, C]
        a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    mx = cam.flatten(1).max(1)[0].clamp_min(1e-8)[:, None, None]
    return (cam / mx).cpu().numpy(), pred.cpu().numpy()


def save_gradcams(model, name, ds, mean, std, class_names, out_dir, file_name_fn, batch=8):
    rows = []
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    m = torch.tensor(mean)[:, None, None]
    s = torch.tensor(std)[:, None, None]
    for x, y, idx in loader:
        cams, preds = gradcam_maps(model, name, x)
        for k in range(x.shape[0]):
            img = ((x[k].detach().cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            heat = cv2.applyColorMap(np.uint8(255 * cams[k]), cv2.COLORMAP_JET)
            over = cv2.addWeighted(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0)
            t, p = class_names[int(y[k])], class_names[int(preds[k])]
            sub = os.path.join(out_dir, t, "correct" if t == p else "wrong")
            os.makedirs(sub, exist_ok=True)
            fname = os.path.splitext(file_name_fn(int(idx[k])))[0] + f"__pred_{p}.png"
            path = os.path.join(sub, fname)
            ok, buf = cv2.imencode(".png", np.concatenate([cv2.cvtColor(img, cv2.COLOR_RGB2BGR), over], 1))
            if ok:
                buf.tofile(path)                                     # safe for non-ASCII paths
            rows.append(dict(Sample_Index=int(idx[k]), File=file_name_fn(int(idx[k])), True_Class=t,
                             Pred_Class=p, Path=path))
    return rows


# =====================================================================================
# 6. Complexity / inference time (untrained model of the same architecture)
# =====================================================================================
def measure_complexity(name, cfg):
    from torch.utils.flop_counter import FlopCounterMode
    model = build_model(name, 8, pretrained=False).to(DEVICE).eval()
    x = torch.randn(1, 3, cfg["IMAGE_SIZE"], cfg["IMAGE_SIZE"], device=DEVICE)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    gflops = fc.get_total_flops() / 1e9                              # FLOPs (= 2 x MACs), attention included

    def timeit(use_amp, warm=50, rep=200):
        prev = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
        ts = []
        with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                             enabled=use_amp and DEVICE.type == "cuda"):
            for _ in range(warm):
                model(x)
            for _ in range(rep):
                if DEVICE.type == "cuda":
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); model(x); e.record(); torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e))
                else:
                    t0 = time.perf_counter(); model(x); ts.append((time.perf_counter() - t0) * 1000)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = prev
        return float(np.median(ts))

    rep = 5 if cfg["DRY_RUN"] else 200
    warm = 2 if cfg["DRY_RUN"] else 50
    ms32 = timeit(False, warm, rep)
    ms16 = timeit(True, warm, rep) if DEVICE.type == "cuda" else float("nan")
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return dict(Model=name, Params_M=round(params_m, 2), GFLOPs=round(gflops, 2),
                Latency_FP32_ms=round(ms32, 2), Latency_FP16_ms=round(ms16, 2),
                Throughput_FP32_img_s=round(1000 / ms32, 1))


# =====================================================================================
# 7. Repeated k-fold run for one model
# =====================================================================================
def run_model(name, cache, all_splits, cfg, history, gradcam_on=True, lr_grid=None,
              transform_kw=None, run_label="main"):
    mean, std = model_norm(name)
    transform_kw = transform_kw or {}
    tf_tr = build_transforms(cfg, mean, std, True, **transform_kw)
    tf_ev = build_transforms(cfg, mean, std, False, resize_mode=transform_kw.get("resize_mode"))
    lr_grid = lr_grid or cfg["LR_GRID"]
    n, C = len(cache.targets), len(cache.classes)
    fold_rows, pred_rows, lr_rows, cam_rows = [], [], [], []

    for r, splits in enumerate(all_splits):
        for f, (tr, va, te) in enumerate(splits):
            tag = dict(Run=run_label, Model=name, Repeat=r + 1, Fold=f + 1)
            seed = cfg["BASE_SEED"] + 1000 * r + f
            train_ds, val_ds, test_ds = SubsetT(cache, tr, tf_tr), SubsetT(cache, va, tf_ev), SubsetT(cache, te, tf_ev)

            # --- learning-rate selection inside the fold (validation loss) ---
            best_model, best_info, best_lr = None, None, None
            for lr in lr_grid:
                model, info = train_one(name, lr, train_ds, val_ds, cfg, seed, tag, history)
                lr_rows.append(dict(tag, LR=lr, **{k: (round(v, 5) if isinstance(v, float) else v)
                                                   for k, v in info.items()}))
                if best_info is None or info["best_val_loss"] < best_info["best_val_loss"]:
                    if best_model is not None:
                        del best_model
                    best_model, best_info, best_lr = model, info, lr
                else:
                    del model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

            # --- test (once) + temperature scaling (fitted on the validation fold) ---
            vlog, vy, _ = predict_logits(best_model, make_loader(val_ds, cfg, False, seed))
            T = fit_temperature(vlog, vy)
            tlog, ty, tidx = predict_logits(best_model, make_loader(test_ds, cfg, False, seed))
            p_raw, p_cal = F.softmax(tlog, 1), F.softmax(tlog / T, 1)
            pred = p_raw.argmax(1)
            yt, yp = ty.numpy(), pred.numpy()
            prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
            fold_rows.append(dict(tag, Selected_LR=best_lr, Best_Epoch=best_info["best_epoch"],
                                  Epochs_Run=best_info["epochs_run"],
                                  Train_Time_s=round(best_info["train_time_s"], 1),
                                  Best_Val_Loss=round(best_info["best_val_loss"], 5),
                                  Val_Acc=round(100 * best_info["best_val_acc"], 2),
                                  Test_Acc=round(100 * accuracy_score(yt, yp), 2),
                                  Test_Precision=round(100 * prec, 2), Test_Recall=round(100 * rec, 2),
                                  Test_Macro_F1=round(100 * f1, 2), Temperature=round(T, 4),
                                  ECE_Raw=round(ece_score(p_raw, ty), 4), ECE_Calibrated=round(ece_score(p_cal, ty), 4),
                                  NLL_Raw=round(F.nll_loss(p_raw.clamp_min(1e-12).log(), ty).item(), 4),
                                  NLL_Calibrated=round(F.nll_loss(p_cal.clamp_min(1e-12).log(), ty).item(), 4)))
            for k in range(len(tidx)):
                i = int(tidx[k])
                row = dict(Run=run_label, Model=name, Repeat=r + 1, Test_Fold=f + 1, Sample_Index=i,
                           File_Name=cache.file_name(i), Site=cache.site(i),
                           True_Class=cache.classes[int(ty[k])], Pred_Class=cache.classes[int(pred[k])],
                           Correct=int(ty[k] == pred[k]),
                           Conf_Raw=round(100 * p_raw[k].max().item(), 3),
                           Conf_Calibrated=round(100 * p_cal[k].max().item(), 3))
                for c in range(C):
                    row[f"P_{cache.classes[c]}"] = round(100 * p_cal[k, c].item(), 3)
                pred_rows.append(row)

            if cfg["SAVE_FOLD_WEIGHTS"]:
                wdir = os.path.join(cfg["OUT_DIR"], "weights", run_label, name.replace("/", "_"))
                os.makedirs(wdir, exist_ok=True)
                torch.save(best_model.state_dict(), os.path.join(wdir, f"rep{r + 1}_fold{f + 1}.pt"))

            if gradcam_on and cfg["GRADCAM"] and name in cfg["GRADCAM_MODELS"] and r == cfg["GRADCAM_REPEAT"]:
                cdir = os.path.join(cfg["OUT_DIR"], "gradcam", name.replace("/", "_"))
                try:
                    rows = save_gradcams(best_model, name, test_ds, mean, std, cache.classes, cdir, cache.file_name,
                                         batch=cfg["GRADCAM_BATCH"])
                    cam_rows += [dict(Model=name, Fold=f + 1, **rw) for rw in rows]
                except Exception as e:
                    print(f"  [Warning] Grad-CAM failed ({name}, fold {f + 1}): {e}")

            fr = fold_rows[-1]
            print(f"  [{run_label}] {name} R{r + 1} F{f + 1:02d} | LR {best_lr:.0e} | ep {fr['Best_Epoch']:3d}/"
                  f"{fr['Epochs_Run']:3d} | Val {fr['Val_Acc']:6.2f} | Test {fr['Test_Acc']:6.2f} | T={T:.2f}")
            del best_model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    return fold_rows, pred_rows, lr_rows, cam_rows


# =====================================================================================
# 8. Statistics
# =====================================================================================
def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar_exact(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def corrected_ttest(diffs, n_train, n_test):
    """Corrected repeated-CV t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004)."""
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.nan, 1.0
    t = d.mean() / math.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(d.mean()), float(t), float(p)


def build_statistics(fold_df, pred_df, models, n_train, n_test):
    acc = fold_df.pivot_table(index=["Repeat", "Fold"], columns="Model", values="Test_Acc")[models]
    f1 = fold_df.pivot_table(index=["Repeat", "Fold"], columns="Model", values="Test_Macro_F1")[models]
    acc_fold = acc.groupby(level="Fold").mean()                      # mean over repeats (fold = block)
    f1_fold = f1.groupby(level="Fold").mean()
    best = acc.mean().idxmax()
    rows = []
    fr_a = stats.friedmanchisquare(*[acc_fold[m] for m in models])
    fr_f = stats.friedmanchisquare(*[f1_fold[m] for m in models])
    rows.append(dict(Test="Friedman (Accuracy, fold-level)", Statistic=round(fr_a.statistic, 3),
                     p=fr_a.pvalue, df=len(models) - 1))
    rows.append(dict(Test="Friedman (Macro F1, fold-level)", Statistic=round(fr_f.statistic, 3),
                     p=fr_f.pvalue, df=len(models) - 1))
    stat_df = pd.DataFrame(rows)

    pair, others = [], [m for m in models if m != best]
    for m in others:
        d = (acc[best] - acc[m]).values
        dfold = (acc_fold[best] - acc_fold[m]).values
        try:
            pw = stats.wilcoxon(acc_fold[best], acc_fold[m]).pvalue
            pwf = stats.wilcoxon(f1_fold[best], f1_fold[m]).pvalue
        except ValueError:
            pw = pwf = 1.0
        mdiff, t, pt = corrected_ttest(d, n_train, n_test)
        mc = []
        for r in sorted(pred_df.Repeat.unique()):
            a = pred_df[(pred_df.Model == best) & (pred_df.Repeat == r)].sort_values("Sample_Index").Correct.values.astype(bool)
            b = pred_df[(pred_df.Model == m) & (pred_df.Repeat == r)].sort_values("Sample_Index").Correct.values.astype(bool)
            mc.append(mcnemar_exact(a, b))
        pair.append(dict(Reference=best, Compared=m, Mean_Diff_pp=round(mdiff, 3),
                         Win=int((dfold > 0).sum()), Tie=int((dfold == 0).sum()), Loss=int((dfold < 0).sum()),
                         Wilcoxon_p_Acc=pw, Wilcoxon_p_F1=pwf, Corrected_t=t, Corrected_t_p=pt,
                         McNemar_b_Rep1=mc[0][0], McNemar_c_Rep1=mc[0][1], McNemar_p_Rep1=mc[0][2],
                         McNemar_p_median_over_repeats=float(np.median([x[2] for x in mc]))))
    pair_df = pd.DataFrame(pair)
    for col in ["Wilcoxon_p_Acc", "Wilcoxon_p_F1", "Corrected_t_p", "McNemar_p_Rep1"]:
        pair_df[col + "_Holm"] = holm(pair_df[col].values)
    rank_df = acc_fold.rank(axis=1, ascending=False).mean().rename("Mean_Rank").reset_index()
    return stat_df, pair_df, rank_df


def summarize(fold_df, pred_df, models, class_names):
    summ, cls_rows, cm_rows = [], [], []
    for m in models:
        fd = fold_df[fold_df.Model == m]
        pdm = pred_df[pred_df.Model == m]
        rep_means = fd.groupby("Repeat").Test_Acc.mean()
        k = int(pdm.Correct.sum())
        n = len(pdm)
        lo, hi = wilson(k, n)
        yt = pdm.True_Class.map({c: i for i, c in enumerate(class_names)}).values
        yp = pdm.Pred_Class.map({c: i for i, c in enumerate(class_names)}).values
        _, _, f1m, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        lr_counts = fd.Selected_LR.value_counts().to_dict()
        summ.append({
            "Model": m, "Pretraining": PRETRAIN_DATA[m], "timm_id": TIMM_IDS[m],
            "Test Acc (%) mean ± SD(all folds)": f"{fd.Test_Acc.mean():.2f} ± {fd.Test_Acc.std(ddof=0):.2f}",
            "SD of repeat means": round(rep_means.std(ddof=0), 2) if len(rep_means) > 1 else np.nan,
            "Macro Precision (%)": f"{fd.Test_Precision.mean():.2f} ± {fd.Test_Precision.std(ddof=0):.2f}",
            "Macro F1 (%)": f"{fd.Test_Macro_F1.mean():.2f} ± {fd.Test_Macro_F1.std(ddof=0):.2f}",
            "Val Acc (%)": f"{fd.Val_Acc.mean():.2f} ± {fd.Val_Acc.std(ddof=0):.2f}",
            "OOF Acc (%) pooled": round(100 * k / n, 2), "OOF 95% CI (Wilson)": f"{lo:.2f}–{hi:.2f}",
            "OOF Macro F1 (%) pooled": round(100 * f1m, 2),
            "Best Epoch mean (min–max)": f"{fd.Best_Epoch.mean():.1f} ({fd.Best_Epoch.min()}–{fd.Best_Epoch.max()})",
            "Selected LR counts": json.dumps({f"{k_:.0e}": int(v) for k_, v in lr_counts.items()}),
            "Train time sum (s, selected LR)": round(fd.Train_Time_s.sum(), 1),
            "ECE raw → calibrated": f"{fd.ECE_Raw.mean():.4f} → {fd.ECE_Calibrated.mean():.4f}",
            "Mean Temperature": round(fd.Temperature.mean(), 3),
        })
        p, r_, f, s = precision_recall_fscore_support(yt, yp, labels=list(range(len(class_names))), zero_division=0)
        for c, cn in enumerate(class_names):
            cls_rows.append(dict(Model=m, Class=cn, Precision=round(100 * p[c], 2), Recall=round(100 * r_[c], 2),
                                 F1=round(100 * f[c], 2), Support=int(s[c])))
        cm = confusion_matrix(yt, yp, labels=list(range(len(class_names))))
        for i, cn in enumerate(class_names):
            cm_rows.append(dict({"Model": m, "True \\ Pred": cn}, **{class_names[j]: int(cm[i, j]) for j in range(len(class_names))}))
    return pd.DataFrame(summ), pd.DataFrame(cls_rows), pd.DataFrame(cm_rows)


def confidence_table(pred_df, models, thresholds):
    rows = []
    for m in models:
        d = pred_df[pred_df.Model == m]
        top2 = d[[c for c in d.columns if c.startswith("P_")]].values
        cls = [c[2:] for c in d.columns if c.startswith("P_")]
        t_idx = d.True_Class.map({c: i for i, c in enumerate(cls)}).values
        top2_acc = np.mean([t_idx[i] in np.argsort(-top2[i])[:2] for i in range(len(d))])
        for col in ["Conf_Raw", "Conf_Calibrated"]:
            for th in thresholds:
                s = d[d[col] >= 100 * th]
                rows.append(dict(Model=m, Confidence=col, Threshold=th, Coverage=round(100 * len(s) / len(d), 2),
                                 Accuracy_Accepted=round(100 * s.Correct.mean(), 2) if len(s) else np.nan,
                                 Errors_Flagged=int(((d[col] < 100 * th) & (d.Correct == 0)).sum()),
                                 Errors_Total=int((d.Correct == 0).sum()),
                                 Top2_Acc=round(100 * top2_acc, 2)))
    return pd.DataFrame(rows)


def site_shortcut_test(pred_df, models, min_share):
    """Building (site) shortcut test.
    If most images of class c come from building s, check whether a model learned 'background of s -> c':
    among images that are not c, are images from s misclassified as c more often than images from other
    buildings? One-sided Fisher exact test."""
    rows = []
    ref = pred_df[(pred_df.Model == models[0]) & (pred_df.Repeat == pred_df.Repeat.min())]
    share = pd.crosstab(ref.True_Class, ref.Site, normalize="index")
    for c in share.index:
        s = share.loc[c].idxmax()
        if share.loc[c, s] < min_share:
            continue
        for m in list(models) + ["(pooled)"]:
            d = pred_df if m == "(pooled)" else pred_df[pred_df.Model == m]
            d = d[d.True_Class != c]
            in_s, out_s = d[d.Site == s], d[d.Site != s]
            a, b = int((in_s.Pred_Class == c).sum()), len(in_s)
            cc, dd = int((out_s.Pred_Class == c).sum()), len(out_s)
            if b == 0:
                rows.append(dict(Class=c, Dominant_Site=s, Site_Share=round(share.loc[c, s], 3), Model=m,
                                 Note="no images of other classes from this building; not testable"))
                continue
            p = stats.fisher_exact([[a, b - a], [cc, dd - cc]], alternative="greater").pvalue
            rows.append(dict(Class=c, Dominant_Site=s, Site_Share=round(share.loc[c, s], 3), Model=m,
                             FP_rate_same_site=round(100 * a / b, 2), FP_same_site=f"{a}/{b}",
                             FP_rate_other_sites=round(100 * cc / dd, 2) if dd else np.nan, FP_other_sites=f"{cc}/{dd}",
                             Fisher_p_one_sided=p,
                             Note="pooled: models share the same images, so not independent (for reference only)" if m == "(pooled)" else ""))
    return pd.DataFrame(rows)


def environment_info(cfg):
    info = dict(Python=sys.version.split()[0], Platform=platform.platform(), PyTorch=torch.__version__,
                timm=timm.__version__, CUDA=torch.version.cuda, cuDNN=torch.backends.cudnn.version(),
                Device=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
                Started=time.strftime("%Y-%m-%d %H:%M:%S"))
    rows = [dict(Key=k, Value=str(v)) for k, v in info.items()]
    rows += [dict(Key=f"CONFIG.{k}", Value=str(v)) for k, v in cfg.items()]
    return pd.DataFrame(rows)


# =====================================================================================
# 9. Main
# =====================================================================================
def main(cfg=CONFIG):
    if cfg["DRY_RUN"]:
        apply_dry_run(cfg)
    os.makedirs(cfg["OUT_DIR"], exist_ok=True)
    seed_everything(cfg["BASE_SEED"])
    env_df = environment_info(cfg)
    print(env_df.head(8).to_string(index=False))

    cache = CachedImages(cfg["DATA_DIR"], cfg["CACHE_MAX_SIDE"])
    class_names = cache.classes
    n = len(cache.targets)
    print(f"{n} images, {len(class_names)} classes: {class_names}")

    all_splits = [make_splits(cache.targets, cfg["NUM_FOLDS"], cfg["BASE_SEED"] + r) for r in range(cfg["N_REPEATS"])]
    n_train, n_test = len(all_splits[0][0][0]), len(all_splits[0][0][2])

    # check and print the split structure
    for r, splits in enumerate(all_splits):
        assert len(splits) == cfg["NUM_FOLDS"]
        tested = np.concatenate([te for _, _, te in splits])
        assert len(tested) == n and len(np.unique(tested)) == n, "each image must be tested exactly once per repeat"
        for tr, va, te in splits:
            assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te)), "overlap between train/validation/test"
            assert len(tr) + len(va) + len(te) == n
    per_cls = np.bincount(cache.targets[all_splits[0][0][2]], minlength=len(class_names))
    print(f"[Split] stratified {cfg['NUM_FOLDS']}-fold x {cfg['N_REPEATS']} repeat(s) | train {n_train} : validation "
          f"{len(all_splits[0][0][1])} : test {n_test} | images per class in a test fold {per_cls.tolist()} | "
          f"LR candidates {cfg['LR_GRID']} | resize {cfg['RESIZE_MODE']}, rotation ±{cfg['ROTATION_DEG']}°, vertical flip p={cfg['VFLIP_P']}"
          + ("  * DRY_RUN (reduced run for checking)" if cfg["DRY_RUN"] else ""))

    # data checks
    dup_df = duplicate_report(cache, all_splits[0], cfg["DUP_HAMMING_MAX"])
    site_df = pd.crosstab(pd.Series([cache.classes[t] for t in cache.targets], name="Class"),
                          pd.Series([cache.site(i) for i in range(n)], name="Site")).reset_index()
    size_df = pd.DataFrame([dict(File=cache.file_name(i), Class=cache.classes[cache.targets[i]], Width=w, Height=h,
                                 Aspect=round(w / h, 3)) for i, (w, h) in enumerate(cache.orig_sizes)])
    print(f"Near-duplicate candidates (Hamming <= {cfg['DUP_HAMMING_MAX']}): {len(dup_df)} pairs, across folds {int(dup_df.Cross_Fold.sum()) if len(dup_df) else 0}")

    history, folds, preds, lrsel, cams, cplx = [], [], [], [], [], []
    t_start = time.time()
    for m in cfg["MODELS"]:
        print(f"\n=== {m} ({TIMM_IDS[m]}) ===")
        cplx.append(measure_complexity(m, cfg))
        fr, pr, lr_, cr = run_model(m, cache, all_splits, cfg, history)
        folds += fr; preds += pr; lrsel += lr_; cams += cr
        pd.DataFrame(folds).to_csv(os.path.join(cfg["OUT_DIR"], "checkpoint_folds.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(preds).to_csv(os.path.join(cfg["OUT_DIR"], "checkpoint_preds.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(history).to_csv(os.path.join(cfg["OUT_DIR"], "checkpoint_history.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(lrsel).to_csv(os.path.join(cfg["OUT_DIR"], "checkpoint_lr_selection.csv"), index=False, encoding="utf-8-sig")

    fold_df, pred_df = pd.DataFrame(folds), pd.DataFrame(preds)
    models = cfg["MODELS"]
    summ_df, cls_df, cm_df = summarize(fold_df, pred_df, models, class_names)
    cplx_df = pd.DataFrame(cplx)
    summ_df = summ_df.merge(cplx_df, on="Model")
    stat_df, pair_df, rank_df = build_statistics(fold_df, pred_df, models, n_train, n_test) if len(models) > 2 else (pd.DataFrame(),) * 3
    conf_df = confidence_table(pred_df, models, cfg["CONF_THRESHOLDS"])
    site_acc = pred_df.groupby(["Model", "Site"]).Correct.agg(["sum", "count"]).reset_index()
    site_acc["Accuracy"] = (100 * site_acc["sum"] / site_acc["count"]).round(2)
    allwrong = pred_df.groupby(["Repeat", "Sample_Index", "File_Name", "True_Class"]).Correct.sum().reset_index()
    allwrong = allwrong[allwrong.Correct == 0]
    shortcut_df = site_shortcut_test(pred_df, models, cfg["SHORTCUT_SITE_SHARE"])

    # ablation
    abl_fold, abl_pred = pd.DataFrame(), pd.DataFrame()
    if cfg["RUN_ABLATION"]:
        conds = {
            "A_stretch_rot20_vflip": dict(resize_mode="stretch", rotation=20, vflip=0.2),
            "B_letterbox_rot20_vflip": dict(resize_mode="letterbox", rotation=20, vflip=0.2),
            "C_letterbox_rot5_novflip": dict(resize_mode="letterbox", rotation=cfg["ROTATION_DEG"], vflip=0.0),
        }
        af, ap = [], []
        for label, kw in conds.items():
            print(f"\n=== Ablation {label} ({cfg['ABLATION_MODEL']}) ===")
            fr, pr, _, _ = run_model(cfg["ABLATION_MODEL"], cache, all_splits[:1], cfg, history, gradcam_on=False,
                                     lr_grid=[cfg["ABLATION_LR"]], transform_kw=kw, run_label=label)
            af += fr; ap += pr
        abl_fold, abl_pred = pd.DataFrame(af), pd.DataFrame(ap)
        geo = ["DEFORMATION", "TILTING"]
        rows = []
        for label in conds:
            d = abl_pred[abl_pred.Run == label]
            fd = abl_fold[abl_fold.Run == label]
            row = dict(Condition=label, Test_Acc=f"{fd.Test_Acc.mean():.2f} ± {fd.Test_Acc.std(ddof=0):.2f}",
                       Macro_F1=f"{fd.Test_Macro_F1.mean():.2f} ± {fd.Test_Macro_F1.std(ddof=0):.2f}")
            yt, yp = d.True_Class.values, d.Pred_Class.values
            _, _, f, _ = precision_recall_fscore_support(yt, yp, labels=class_names, zero_division=0)
            for c, cn in enumerate(class_names):
                row[f"F1_{cn}"] = round(100 * f[c], 2)
            row["Deformation<->Tilting errors"] = int(sum((d.True_Class == a) & (d.Pred_Class == b)
                                                          for a, b in [(geo[0], geo[1]), (geo[1], geo[0])]).sum())
            rows.append(row)
        abl_sum = pd.DataFrame(rows)
        ref = abl_fold[abl_fold.Run == "C_letterbox_rot5_novflip"].sort_values("Fold").Test_Acc.values
        abl_sum["Wilcoxon_p_vs_C"] = [
            (stats.wilcoxon(abl_fold[abl_fold.Run == l].sort_values("Fold").Test_Acc.values, ref).pvalue
             if l != "C_letterbox_rot5_novflip" and np.any(abl_fold[abl_fold.Run == l].sort_values("Fold").Test_Acc.values != ref)
             else np.nan) for l in conds]
    else:
        abl_sum = pd.DataFrame()

    env_df = pd.concat([env_df, pd.DataFrame([dict(Key="Total_Runtime_s", Value=round(time.time() - t_start, 1))])])
    path = os.path.join(cfg["OUT_DIR"], cfg["EXCEL_NAME"])
    pred_df.to_csv(os.path.join(cfg["OUT_DIR"], "oof_predictions.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(history).to_csv(os.path.join(cfg["OUT_DIR"], "training_history.csv"), index=False, encoding="utf-8-sig")
    if len(abl_pred):
        abl_pred.to_csv(os.path.join(cfg["OUT_DIR"], "ablation_predictions.csv"), index=False, encoding="utf-8-sig")
    if cams:
        pd.DataFrame(cams).to_csv(os.path.join(cfg["OUT_DIR"], "gradcam_index.csv"), index=False, encoding="utf-8-sig")

    sheets = [("01_Summary", summ_df), ("02_Fold_Details", fold_df), ("03_LR_Selection", pd.DataFrame(lrsel)), ("04_OOF_Class_Metrics", cls_df), ("05_OOF_Confusion", cm_df), ("06_Stats_Global", stat_df), ("07_Stats_Pairwise", pair_df), ("08_Mean_Rank", rank_df), ("09_Confidence_Triage", conf_df), ("10_Site_Accuracy", site_acc), ("11_Site_x_Class", site_df), ("12_All_Models_Wrong", allwrong), ("12b_Site_Shortcut_Test", shortcut_df), ("13_Complexity", cplx_df), ("14_Ablation_Summary", abl_sum), ("15_Ablation_Folds", abl_fold), ("16_NearDuplicates", dup_df), ("17_Image_Sizes", size_df), ("18_Environment", env_df)]
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as w:
            for name, df in sheets:
                (df if len(df.columns) else pd.DataFrame({"note": ["(none)"]})).to_excel(w, sheet_name=name, index=False)
    except Exception as e:
        print(f"[Warning] Could not save the workbook ({e}); saving each sheet as CSV.")
        sdir = os.path.join(cfg["OUT_DIR"], "sheets_csv")
        os.makedirs(sdir, exist_ok=True)
        for name, df in sheets:
            df.to_csv(os.path.join(sdir, f"{name}.csv"), index=False, encoding="utf-8-sig")
    print("\n" + "=" * 70)
    print(summ_df[["Model", "Test Acc (%) mean ± SD(all folds)", "Macro F1 (%)", "OOF Acc (%) pooled",
                   "GFLOPs", "Latency_FP32_ms"]].to_string(index=False))
    if len(pair_df):
        print(pair_df[["Reference", "Compared", "Mean_Diff_pp", "Wilcoxon_p_Acc_Holm", "Corrected_t_p_Holm",
                       "McNemar_p_Rep1_Holm"]].to_string(index=False))
    print(f"\n[Saved] {path}")


if __name__ == "__main__":
    main()

# -------------------------------------------------------------------------------------
# Runtime: about 12-14 h for 6 models x 10 folds x 4 learning-rate candidates on one
# NVIDIA RTX PRO 6000 Blackwell Max-Q workstation GPU (N_REPEATS=1, RUN_ABLATION=False).
# -------------------------------------------------------------------------------------
