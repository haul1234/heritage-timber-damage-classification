# -*- coding: utf-8 -*-
"""
Runs the full baseline experiment: data check -> 10-fold training/evaluation -> tables and figures.

train_eval_cv.py and make_tables_figures.py must be in the same folder. All experimental settings
(models, learning rates, augmentation) come from CONFIG in train_eval_cv.py; only the data and
output folders are set here.

Usage (from this folder):
  1) check data only:  python run_experiment.py --data data/HBIM_Timber_Damage_Dataset/images --check-only
  2) quick test run:   python run_experiment.py --data data/HBIM_Timber_Damage_Dataset/images --dry-run
                       (3 folds, 2 epochs; a few minutes; results in results_dryrun/)
  3) full experiment:  python run_experiment.py --data data/HBIM_Timber_Damage_Dataset/images --out results

If the run stops, the same command resumes: models already finished are loaded from
checkpoint_*.csv in the output folder (use --no-resume to start again).
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPECTED_CLASSES = ["CRACK", "CRUSHING", "DAMAGE", "DEFORMATION", "DISCOLORATION",
                    "INSECTBOREHOLES", "JOINTSEPARATION", "TILTING"]
PER_CLASS = 50
EXTS = (".png", ".jpg", ".jpeg")
NAME_RE = re.compile(r"^([A-Z]{3})_([A-Z]{3})_VIS_SEG_(\d{5})_([A-Z]+)\.(png|jpg|jpeg)$", re.IGNORECASE)


class Tee:
    """Write to the console and to the log file at the same time."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        try:
            self.out.write(s)
        except UnicodeEncodeError:  # characters the console encoding (e.g. cp949) cannot show are replaced by ? on screen only (log keeps the original)
            enc = getattr(self.out, "encoding", None) or "utf-8"
            self.out.write(s.encode(enc, "replace").decode(enc))
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()
        self.f.flush()


def list_images(root):
    rows = []
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(EXTS):
                rows.append((cls, fn, os.path.join(d, fn)))
    return rows


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def preflight(data):
    """Check the data folder. Problems that must stop the experiment go to errors, items to review go to warns."""
    from PIL import Image
    errors, warns = [], []
    print(f"\n[1/3] Data check: {data}")
    if not os.path.isdir(data):
        return [f"Data folder not found: {data}"], []
    rows = list_images(data)
    classes = sorted({c for c, _, _ in rows})
    upper = [c.upper() for c in classes]
    if sorted(upper) != EXPECTED_CLASSES:
        errors.append(f"Class folders differ from the 8 damage types: {classes}")
    cnt = Counter(c for c, _, _ in rows)
    for c in classes:
        if cnt[c] != PER_CLASS:
            errors.append(f"{c}: {cnt[c]} images (expected {PER_CLASS})")
    if len(rows) != PER_CLASS * len(EXPECTED_CLASSES):
        errors.append(f"{len(rows)} images in total (expected {PER_CLASS * len(EXPECTED_CLASSES)})")

    # non-image files (hidden files excluded)
    for cls in classes:
        others = [f for f in os.listdir(os.path.join(data, cls))
                  if not f.lower().endswith(EXTS) and not f.startswith(".") and f.lower() not in ("thumbs.db", "desktop.ini")]
        if others:
            warns.append(f"Non-image files in {cls}: {others[:5]}")

    # file-name pattern, type matches folder, readable image, size, exact duplicates
    sites = defaultdict(Counter)
    hashes = defaultdict(list)
    sizes = Counter()
    for cls, fn, path in rows:
        m = NAME_RE.match(fn)
        if not m:
            warns.append(f"File name does not follow the pattern: {cls}/{fn}")
            site = "_".join(fn.split("_")[:2])
        else:
            site = f"{m.group(1)}_{m.group(2)}".upper()
            if m.group(4).upper() != cls.upper():
                errors.append(f"Damage type in file name differs from folder: {cls}/{fn}")
        sites[cls.upper()][site] += 1
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                w, h = im.size
            sizes[round(w / h, 2)] += 1
        except Exception as e:
            errors.append(f"Cannot open image: {cls}/{fn} ({e})")
        hashes[md5(path)].append(f"{cls}/{fn}")
    dups = [v for v in hashes.values() if len(v) > 1]
    for v in dups:
        errors.append(f"Files with identical content: {v}")

    # images per damage type and building
    all_sites = sorted({s for c in sites.values() for s in c})
    print(f"  {len(rows)} images, {len(all_sites)} source codes: {', '.join(all_sites)}")
    head = f"  {'Type':<16}" + "".join(f"{s:>9}" for s in all_sites) + f"{'Total':>6}"
    print(head)
    for c in EXPECTED_CLASSES:
        if c in sites:
            print(f"  {c:<16}" + "".join(f"{sites[c].get(s, 0) or '-':>9}" for s in all_sites) + f"{sum(sites[c].values()):>6}")
    print(f"  Aspect ratio (width/height) counts: {dict(sizes)}")
    single = [c for c in EXPECTED_CLASSES if c in sites and len(sites[c]) == 1]
    if single:
        print(f"  Types from a single building: {single}")

    return errors, warns


def environment_check():
    import torch
    print("\n[Environment]")
    print(f"  Python {sys.version.split()[0]} | PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  GPU: {p.name}, {p.total_memory / 1024 ** 3:.0f} GB")
        return True
    print("  [Warning] No CUDA GPU found. The full experiment cannot be completed on a CPU.")
    return False


def install_resume(mod, out_dir):
    """Wrap run_model so that finished models are loaded from checkpoint_*.csv and only the remaining models are trained."""
    import pandas as pd
    paths = {k: os.path.join(out_dir, f"checkpoint_{k}.csv") for k in ("folds", "preds", "history", "lr_selection")}
    if not all(os.path.exists(p) for p in (paths["folds"], paths["preds"])):
        return []
    folds = pd.read_csv(paths["folds"])
    nfold = mod.CONFIG["NUM_FOLDS"] * mod.CONFIG["N_REPEATS"]
    done = [m for m, g in folds.groupby("Model") if len(g) == nfold]
    if not done:
        return []
    preds = pd.read_csv(paths["preds"])
    hist = pd.read_csv(paths["history"]) if os.path.exists(paths["history"]) else pd.DataFrame(columns=["Model"])
    lrs = pd.read_csv(paths["lr_selection"]) if os.path.exists(paths["lr_selection"]) else pd.DataFrame(columns=["Model"])
    original = mod.run_model

    def recs(df, m):
        return df[df.Model == m].to_dict("records")

    def run_model(name, cache, all_splits, cfg, history, *a, **kw):
        if name in done and kw.get("run_label", "main") == "main":
            print(f"  [Resume] {name}: loaded results of the previous run ({nfold} folds)")
            history.extend(recs(hist, name))
            return recs(folds, name), recs(preds, name), recs(lrs, name), []
        return original(name, cache, all_splits, cfg, history, *a, **kw)

    mod.run_model = run_model
    return done


def main():
    ap = argparse.ArgumentParser(description="HBIM timber damage classification: baseline experiment runner")
    ap.add_argument("--data", required=True, help="image folder with the 8 damage-type folders")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--check-only", action="store_true", help="check the data folder only, then stop")
    ap.add_argument("--dry-run", action="store_true", help="quick test run: 3 folds, 2 epochs (output folder gets the suffix _dryrun)")
    ap.add_argument("--no-resume", action="store_true", help="train all models again even if checkpoint_*.csv files exist")
    ap.add_argument("--skip-assets", action="store_true", help="do not run make_tables_figures.py after training")
    ap.add_argument("--force", action="store_true", help="run even if the data check reports errors (not recommended)")
    args = ap.parse_args()

    out = args.out + ("_dryrun" if args.dry_run else "")
    os.makedirs(out, exist_ok=True)
    sys.stdout = Tee(os.path.join(out, "run_log.txt"))
    print("=" * 70)
    print(f"Start {time.strftime('%Y-%m-%d %H:%M:%S')} | data {args.data} | output {out}")

    errors, warns = preflight(args.data)
    for w in warns:
        print(f"  [Check] {w}")
    for e in errors:
        print(f"  [Error] {e}")
    if errors and not args.force:
        print("\nStopped because the data check found errors. Fix them and run again (use --force to ignore).")
        sys.exit(1)
    print("  Data check passed" if not errors else "  Errors found; continuing because of --force")
    if args.check_only:
        return

    has_gpu = environment_check()
    if not has_gpu and not args.dry_run:
        print("The full experiment is not started without a GPU.")
        sys.exit(1)

    import train_eval_cv as T
    cfg = T.CONFIG
    cfg.update(DATA_DIR=args.data, OUT_DIR=out, DRY_RUN=args.dry_run)
    if args.dry_run:
        T.apply_dry_run(cfg)  # apply first so that resuming uses the reduced number of folds
    print(f"\n[2/3] Settings: models {cfg['MODELS']}")
    print(f"  LR candidates {cfg['LR_GRID']} | {cfg['NUM_FOLDS']}-fold x {cfg['N_REPEATS']} repeat(s) | input {cfg['IMAGE_SIZE']} | "
          f"max {cfg['EPOCHS']} epochs, early stopping {cfg['PATIENCE']}"
          + (" | * dry run (reduced settings)" if args.dry_run else ""))
    if not args.no_resume:
        done = install_resume(T, out)
        if done:
            print(f"  Resume: finished models {done} are not trained again")

    t0 = time.time()
    T.main(cfg)
    print(f"\nExperiment time {(time.time() - t0) / 3600:.2f} h")

    if args.skip_assets:
        return
    print("\n[3/3] Tables and figures (make_tables_figures.py)")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    r = subprocess.run([sys.executable, os.path.join(HERE, "make_tables_figures.py"), out, args.data],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    print(r.stdout[-4000:])
    if r.returncode != 0:
        print(r.stderr[-4000:])
        print("Error in make_tables_figures.py. The result workbook has been saved.")
        sys.exit(1)
    print(f"\nDone {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results: {out} (paper_assets folder, oof_predictions.csv, run_log.txt)")


if __name__ == "__main__":
    main()