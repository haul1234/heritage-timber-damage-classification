# -*- coding: utf-8 -*-
"""
Summarises the output of train_eval_cv.py into tables, figures and the public metadata files.

Usage:  python make_tables_figures.py <results folder> [<image folder>]
        e.g. python make_tables_figures.py results data/HBIM_Timber_Damage_Dataset/images

Reads <results>/cv_results_6models.xlsx and <results>/oof_predictions.csv and writes <results>/paper_assets/:
  metadata.csv, benchmark_folds.csv   public metadata and 10-fold split (published with the dataset)
  paper_tables.xlsx                   summary tables (sheet names follow an earlier draft numbering)
  fig2_class_f1.png                   class-wise F1 per model            (paper version: make_paper_figures.py)
  fig3_confusion_best.png             confusion matrix of the best model (the paper shows all models pooled: make_paper_figures.py)
  fig1_fold_accuracy.png, fig5_confidence_triage.png, fig1_sample_grid.png
                                      additional figures not used in the paper
  key_numbers.txt / .json             summary numbers (labels R01-R31)
"""
import os
import sys
for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")  # avoid print errors for –, χ² etc. on consoles with a legacy code page (e.g. cp949)
    except Exception:
        pass
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
XLS = os.path.join(RES, "cv_results_6models.xlsx")
OUT = os.path.join(RES, "paper_assets")
os.makedirs(OUT, exist_ok=True)

LABEL = {"CRACK": "Crack", "CRUSHING": "Crushing", "DAMAGE": "Damage", "DEFORMATION": "Deformation",
         "DISCOLORATION": "Discoloration", "INSECTBOREHOLES": "Insect boreholes",
         "JOINTSEPARATION": "Joint separation", "TILTING": "Tilting"}
CLUSTER_A = ["CRUSHING", "DAMAGE", "JOINTSEPARATION"]
CLUSTER_B = ["DEFORMATION", "TILTING"]
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666"})

X = pd.ExcelFile(XLS)
S = lambda name: X.parse(name)
summ, folds, cls, cm = S("01_Summary"), S("02_Fold_Details"), S("04_OOF_Class_Metrics"), S("05_OOF_Confusion")
glob, pair, rank = S("06_Stats_Global"), S("07_Stats_Pairwise"), S("08_Mean_Rank")
conf, site, cplx = S("09_Confidence_Triage"), S("10_Site_Accuracy"), S("13_Complexity")
allwrong, dup, sizes, env = S("12_All_Models_Wrong"), S("16_NearDuplicates"), S("17_Image_Sizes"), S("18_Environment")
shortcut = S("12b_Site_Shortcut_Test") if "12b_Site_Shortcut_Test" in X.sheet_names else pd.DataFrame()
if "Class" not in shortcut.columns:
    shortcut = pd.DataFrame()
abl_sum = S("14_Ablation_Summary")
if "Condition" not in abl_sum.columns:
    abl_sum = pd.DataFrame()
abl_fold = S("15_Ablation_Folds")
preds = pd.read_csv(os.path.join(RES, "oof_predictions.csv"))
abl_pred_path = os.path.join(RES, "ablation_predictions.csv")
abl_pred = pd.read_csv(abl_pred_path) if os.path.exists(abl_pred_path) else pd.DataFrame()

MODELS = list(summ.Model)
CLASSES = [c for c in cm.columns if c not in ("Model", "True \\ Pred")]
K = {}


def ms(series):
    return f"{series.mean():.2f} ± {series.std(ddof=0):.2f}"


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------- overall performance ----------------
acc_mean = folds.groupby("Model").Test_Acc.mean().loc[MODELS]
order = acc_mean.sort_values(ascending=False).index.tolist()
best = order[0]
fb = folds[folds.Model == best]
sb = summ.set_index("Model")
K["R01_best_model"] = best
K["R02_best_acc"] = ms(fb.Test_Acc) + " %"
K["R03_best_f1"] = ms(fb.Test_Macro_F1) + " %"
K["R04_best_oof"] = f"{sb.loc[best, 'OOF Acc (%) pooled']:.2f} % (95% CI {sb.loc[best, 'OOF 95% CI (Wilson)']} %)"
K["R05_ranking"] = " > ".join(f"{m} ({acc_mean[m]:.2f} %)" for m in order)
ga = glob[glob.Test.str.contains("Accuracy")].iloc[0]
gf = glob[glob.Test.str.contains("F1")].iloc[0]
K["R06_friedman_acc"] = f"χ²({int(ga.df)}) = {ga.Statistic:.2f}, p {fmt_p(ga.p) if ga.p < 0.001 else '= ' + fmt_p(ga.p)}"
K["R07_friedman_f1"] = f"χ²({int(gf.df)}) = {gf.Statistic:.2f}, p {fmt_p(gf.p) if gf.p < 0.001 else '= ' + fmt_p(gf.p)}"
pair["Significant"] = (pair.Wilcoxon_p_Acc_Holm < 0.05) & (pair.McNemar_p_Rep1_Holm < 0.05)
K["R08_significantly_lower"] = ", ".join(pair[pair.Significant].Compared) or "(none)"
top_group = [best] + pair[~pair.Significant].Compared.tolist()
K["R09_top_group"] = ", ".join(top_group)
fold_mean = folds.groupby(["Fold"]).Test_Acc.mean()
K["R10_hardest_fold"] = f"Fold {fold_mean.idxmin()} (mean over models {fold_mean.min():.2f} %, other folds {fold_mean.drop(fold_mean.idxmin()).min():.2f}–{fold_mean.drop(fold_mean.idxmin()).max():.2f} %)"
gap = (folds.groupby("Model").Val_Acc.mean() - folds.groupby("Model").Test_Acc.mean()).loc[MODELS]
K["R11_val_test_gap"] = f"max {gap.idxmax()} {gap.max():.2f} pp, range {gap.min():.2f}–{gap.max():.2f} pp"
lr_sel = folds.groupby(["Model", "Selected_LR"]).size().unstack(fill_value=0)
K["R12_selected_lr"] = "; ".join(f"{m}: " + ", ".join(f"{lr:.0e}×{int(n)}" for lr, n in lr_sel.loc[m].items() if n)
                                 for m in MODELS)

# ---------------- classes and misclassifications ----------------
F1 = cls.pivot(index="Model", columns="Class", values="F1").loc[MODELS][CLASSES]
cmean = F1.mean().sort_values()
K["R13_hardest_class"] = f"{LABEL[cmean.index[0]]} (mean F1 over models {cmean.iloc[0]:.2f} %), {LABEL[cmean.index[1]]} ({cmean.iloc[1]:.2f} %)"
K["R14_easiest_class"] = f"{LABEL[cmean.index[-1]]} ({cmean.iloc[-1]:.2f} %), {LABEL[cmean.index[-2]]} ({cmean.iloc[-2]:.2f} %)"
lowest_per_model = F1.idxmin(axis=1)
K["R15_lowest_class_consistency"] = f"lowest-F1 class = {LABEL[cmean.index[0]]} in {(lowest_per_model == cmean.index[0]).sum()}/{len(MODELS)} models"
K["R16_best_class_f1"] = ", ".join(f"{LABEL[c]} {F1.loc[best, c]:.1f}" for c in CLASSES)
best_cls_count = (F1.idxmax(axis=0) == best).sum()
K["R17_best_wins_classes"] = f"classes with the highest F1 — {best}: {best_cls_count}/8"

tot = np.zeros((len(CLASSES), len(CLASSES)))
for m in MODELS:
    tot += cm[cm.Model == m][CLASSES].values
off = tot.copy()
np.fill_diagonal(off, 0)
idx = {c: i for i, c in enumerate(CLASSES)}
pairs = sorted(((off[i, j], CLASSES[i], CLASSES[j]) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j),
               reverse=True)[:4]
K["R18_top_confusions_pooled"] = "; ".join(f"{LABEL[a]} → {LABEL[b]} {int(n)}" for n, a, b in pairs)


def within(mat, group):
    g = [idx[c] for c in group]
    return int(sum(mat[i, j] for i in g for j in g if i != j))


bmat = cm[cm.Model == best][CLASSES].values.astype(float)
boff = bmat.copy()
np.fill_diagonal(boff, 0)
tA, tB, tAll = within(off, CLUSTER_A), within(off, CLUSTER_B), int(off.sum())
bA, bB, bAll = within(boff, CLUSTER_A), within(boff, CLUSTER_B), int(boff.sum())
K["R19_cluster_share"] = (f"of {tAll} errors: Damage–Joint separation–Crushing {tA} ({100 * tA / tAll:.1f} %), "
                          f"Deformation–Tilting {tB} ({100 * tB / tAll:.1f} %), together {100 * (tA + tB) / tAll:.1f} %; "
                          f"{best}: {bA + bB} of {bAll} ({100 * (bA + bB) / max(bAll, 1):.1f} %)")
K["R20_all_models_wrong"] = f"{allwrong.Sample_Index.nunique()} images (" + ", ".join(
    f"{LABEL.get(c, c)} {n}" for c, n in allwrong.drop_duplicates('Sample_Index').True_Class.value_counts().items()) + ")"

# ---------------- ablation ----------------
if len(abl_sum):
    a = abl_sum.set_index("Condition")
    K["R21_ablation"] = "; ".join(
        f"{c}: Acc {a.loc[c, 'Test_Acc']}, F1(Def) {a.loc[c, 'F1_DEFORMATION']:.1f}, F1(Tilt) {a.loc[c, 'F1_TILTING']:.1f}, "
        f"Def↔Tilt errors {int(a.loc[c, 'Deformation<->Tilting errors'])}" for c in a.index)
    K["R22_ablation_p"] = "; ".join(f"{c} vs C: Wilcoxon p = {fmt_p(p)}" for c, p in a["Wilcoxon_p_vs_C"].items() if pd.notna(p))

# ---------------- calibration and confidence thresholds ----------------
fbm = folds[folds.Model == best]
K["R23_calibration"] = (f"{best}: mean temperature T = {fbm.Temperature.mean():.2f}, ECE {fbm.ECE_Raw.mean():.3f} → "
                        f"{fbm.ECE_Calibrated.mean():.3f}, NLL {fbm.NLL_Raw.mean():.3f} → {fbm.NLL_Calibrated.mean():.3f}")
cb = conf[(conf.Model == best) & (conf.Confidence == "Conf_Calibrated")].set_index("Threshold")
K["R24_triage"] = "; ".join(f"τ={t:.1f}: accepted {r.Coverage:.1f} %, accuracy {r.Accuracy_Accepted:.2f} %, errors flagged for review {int(r.Errors_Flagged)}/{int(r.Errors_Total)}"
                            for t, r in cb.iterrows())
K["R25_top2"] = f"{best} top-2 accuracy {cb.Top2_Acc.iloc[0]:.2f} %"
pb = preds[preds.Model == best]
hi_err = pb[(pb.Correct == 0) & (pb.Conf_Calibrated >= 90)]
K["R26_high_conf_errors"] = f"errors with calibrated confidence ≥ 90 %: {len(hi_err)}: " + ", ".join(
    f"{LABEL[t]}→{LABEL[p]}" for t, p in zip(hi_err.True_Class, hi_err.Pred_Class))

# ---------------- building bias ----------------
if len(shortcut):
    sc = shortcut[(shortcut.Class == "CRACK") & shortcut.FP_same_site.notna()]
    K["R27_shortcut_crack"] = "; ".join(f"{r.Model}: {r.FP_same_site} vs {r.FP_other_sites} (p = {fmt_p(r.Fisher_p_one_sided)})"
                                        for r in sc.itertuples())
sacc = site[site.Model == best].set_index("Site")
K["R28_site_acc_best"] = ", ".join(f"{s_} {r.Accuracy:.1f} % ({int(r['sum'])}/{int(r['count'])})" for s_, r in sacc.iterrows())

# ---------------- data and environment ----------------
K["R29_image_sizes"] = (f"long side median {np.median(np.maximum(sizes.Width, sizes.Height)):.0f}px "
                        f"(range {np.maximum(sizes.Width, sizes.Height).min()}–{np.maximum(sizes.Width, sizes.Height).max()}), "
                        f"aspect ratio (width/height) median {sizes.Aspect.median():.2f} (range {sizes.Aspect.min():.2f}–{sizes.Aspect.max():.2f})")
K["R30_near_duplicates"] = f"near-duplicate candidates by Hamming distance: {len(dup)} pairs ({int(dup.Cross_Fold.sum()) if len(dup) else 0} across folds)"
envd = dict(zip(env.Key, env.Value))
K["R31_environment"] = (f"Python {envd.get('Python')}, PyTorch {envd.get('PyTorch')}, timm {envd.get('timm')}, CUDA {envd.get('CUDA')}, "
                        f"cuDNN {envd.get('cuDNN')}, {envd.get('Device')}, {envd.get('Platform')}, total runtime {float(envd.get('Total_Runtime_s', 0)) / 3600:.1f} h")

with open(os.path.join(OUT, "key_numbers.txt"), "w", encoding="utf-8") as f:
    for k, v in K.items():
        f.write(f"[{k.split('_')[0]}] {k}\n    {v}\n")
json.dump(K, open(os.path.join(OUT, "key_numbers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------- tables ----------------
t3 = pd.DataFrame({
    "Model": MODELS,
    "Pre-training": [sb.loc[m, "Pretraining"] for m in MODELS],
    "Test Acc (%)": [ms(folds[folds.Model == m].Test_Acc) for m in MODELS],
    "Macro Precision (%)": [ms(folds[folds.Model == m].Test_Precision) for m in MODELS],
    "Macro F1 (%)": [ms(folds[folds.Model == m].Test_Macro_F1) for m in MODELS],
    "Val Acc (%)": [ms(folds[folds.Model == m].Val_Acc) for m in MODELS],
    "OOF Acc (%) [95% CI]": [f"{sb.loc[m, 'OOF Acc (%) pooled']:.2f} [{sb.loc[m, 'OOF 95% CI (Wilson)']}]" for m in MODELS],
    "Mean rank": [round(float(rank.set_index('Model').loc[m, 'Mean_Rank']), 2) for m in MODELS],
})
t4 = pair[["Compared", "Mean_Diff_pp", "Win", "Tie", "Loss", "Wilcoxon_p_Acc_Holm", "Wilcoxon_p_F1_Holm",
           "McNemar_b_Rep1", "McNemar_c_Rep1", "McNemar_p_Rep1_Holm", "Corrected_t_p_Holm", "Significant"]].copy()
t4.insert(0, "Reference", best)
t5 = abl_sum.copy()
t6 = conf[(conf.Model == best)].copy()
t7 = shortcut.copy()
t8 = cplx.copy()
with pd.ExcelWriter(os.path.join(OUT, "paper_tables.xlsx"), engine="openpyxl") as w:
    t3.to_excel(w, sheet_name="Table3_Overall", index=False)
    t4.to_excel(w, sheet_name="Table4_Pairwise", index=False)
    F1.round(2).rename(columns=LABEL).reset_index().to_excel(w, sheet_name="Fig2_ClassF1_values", index=False)
    t5.to_excel(w, sheet_name="Table5_Ablation", index=False)
    t6.to_excel(w, sheet_name="Table6_Confidence", index=False)
    t7.to_excel(w, sheet_name="Table7_SiteShortcut", index=False)
    t8.to_excel(w, sheet_name="Table8_Complexity", index=False)

# ---------------- figures ----------------
# fold accuracy (not in the paper)
fig, ax = plt.subplots(figsize=(6.3, 3.2))
rng = np.random.default_rng(0)
ordr = acc_mean.sort_values().index.tolist()
for i, m in enumerate(ordr):
    v = folds[folds.Model == m].Test_Acc.values
    ax.scatter(v, i + rng.uniform(-.12, .12, len(v)), s=18, color=GREY, edgecolor="white", linewidth=.5, zorder=2)
    ax.errorbar(v.mean(), i, xerr=v.std(ddof=0), fmt="o", color=BLUE, ms=7, capsize=3, lw=2, zorder=3, mec="white", mew=1.2)
    ax.text(1.01, i, f"{v.mean():.2f} ± {v.std(ddof=0):.2f}", va="center", fontsize=8.5, transform=ax.get_yaxis_transform())
ax.set_yticks(range(len(ordr)))
ax.set_yticklabels(ordr)
ax.set_xlabel("Test accuracy per fold (%)")
ax.grid(axis="x", color="#e6e6e6", lw=.8)
ax.set_axisbelow(True)
ax.scatter([], [], s=18, color=GREY, label="Individual fold")
ax.errorbar([], [], xerr=[], fmt="o", color=BLUE, label="Mean ± SD")
ax.legend(loc="upper left", frameon=False, fontsize=8)
plt.tight_layout()
plt.subplots_adjust(right=0.80)
fig.savefig(os.path.join(OUT, "fig1_fold_accuracy.png"), dpi=300)
plt.close()

# class-wise F1 (paper version: make_paper_figures.py)
fig, ax = plt.subplots(figsize=(6.3, 3.0))
ax.imshow(F1.values[::-1], cmap=SEQ, vmin=max(0, F1.values.min() - 5), vmax=100, aspect="auto")
for i, m in enumerate(F1.index[::-1]):
    for j, c in enumerate(CLASSES):
        v = F1.loc[m, c]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v >= 84 else "#191919")
ax.set_xticks(range(len(CLASSES)))
ax.set_xticklabels([LABEL[c] for c in CLASSES], rotation=30, ha="right")
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels(F1.index[::-1])
[s_.set_visible(False) for s_ in ax.spines.values()]
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_class_f1.png"), dpi=300)
plt.close()

# confusion matrix of the best model (not in the paper)
q = bmat.astype(int)
vmax = q.sum(1).max()
fig, ax = plt.subplots(figsize=(5.4, 4.6))
ax.imshow(q, cmap=SEQ, vmin=0, vmax=vmax)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        if q[i, j]:
            ax.text(j, i, q[i, j], ha="center", va="center", fontsize=9,
                    color="white" if q[i, j] > 0.6 * vmax else "#191919",
                    fontweight="bold" if i != j and q[i, j] >= 3 else "normal")
ax.set_xticks(range(len(CLASSES)))
ax.set_xticklabels([LABEL[c] for c in CLASSES], rotation=40, ha="right")
ax.set_yticks(range(len(CLASSES)))
ax.set_yticklabels([LABEL[c] for c in CLASSES])
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
[s_.set_visible(False) for s_ in ax.spines.values()]
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_confusion_best.png"), dpi=300)
plt.close()

# calibrated confidence threshold (not in the paper)
th = np.arange(0, 100, 1)
cov = [100 * (pb.Conf_Calibrated >= t).mean() for t in th]
acc = [100 * pb[pb.Conf_Calibrated >= t].Correct.mean() if (pb.Conf_Calibrated >= t).any() else np.nan for t in th]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.plot(th, acc, color=BLUE, lw=2, label="Accuracy of auto-recorded predictions")
ax.plot(th, cov, color=ORANGE, lw=2, label="Coverage (share auto-recorded)")
ax.set_xlabel("Calibrated confidence threshold τ (%)")
ax.set_ylabel("%")
ax.set_ylim(0, 101)
ax.grid(color="#e6e6e6", lw=.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_confidence_triage.png"), dpi=300)
plt.close()

# ablation, geometric classes (only if the ablation was run)
if len(abl_sum):
    conds = abl_sum.Condition.tolist()
    short = {c: c.split("_", 1)[0] for c in conds}
    vals = abl_sum.set_index("Condition")[["F1_DEFORMATION", "F1_TILTING"]]
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    xx = np.arange(len(conds))
    ax.bar(xx - 0.18, vals.F1_DEFORMATION, 0.34, color=BLUE, label="Deformation F1")
    ax.bar(xx + 0.18, vals.F1_TILTING, 0.34, color=ORANGE, label="Tilting F1")
    ax.set_xticks(xx)
    ax.set_xticklabels(["A\nstretch, rot ±20°,\nvflip", "B\nletterbox, rot ±20°,\nvflip", "C\nletterbox, rot ±5°"], fontsize=8)
    ax.set_ylabel("OOF F1 (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e6e6e6", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_ablation_geometric.png"), dpi=300)
    plt.close()

# ---------------- public metadata and split files ----------------
p1 = preds[(preds.Model == MODELS[0]) & (preds.Repeat == preds.Repeat.min())].sort_values("Sample_Index")
meta = p1[["File_Name", "True_Class"]].copy()
meta.columns = ["file_name", "damage_type"]
codes = meta.file_name.str.split("_")
meta["heritage_code"] = codes.str[0]
meta["building_code"] = codes.str[:2].str.join("_")
sz = sizes.rename(columns={"File": "file_name", "Width": "width", "Height": "height"})[["file_name", "width", "height"]]
meta = meta.merge(sz, on="file_name", how="left")
meta.to_csv(os.path.join(OUT, "metadata.csv"), index=False, encoding="utf-8")
folds_out = meta[["file_name", "damage_type", "building_code"]].copy()
folds_out["test_fold"] = p1.Test_Fold.values
folds_out.to_csv(os.path.join(OUT, "benchmark_folds.csv"), index=False, encoding="utf-8")

# ---------------- sample images per damage type (not in the paper) ----------------
if len(sys.argv) > 2 and os.path.isdir(sys.argv[2]):
    from PIL import Image
    data_dir = sys.argv[2]
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(12, 3.4))
    for j, cname in enumerate(CLASSES):
        files = sorted(meta[meta.damage_type == cname].file_name)[:2]
        for i in range(2):
            ax = axes[i, j]
            ax.axis("off")
            if i < len(files):
                with Image.open(os.path.join(data_dir, cname, files[i])) as im:
                    im = im.convert("RGB")
                    im.thumbnail((600, 600))
                    ax.imshow(im)
            if i == 0:
                ax.set_title(LABEL[cname], fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_sample_grid.png"), dpi=300)
    plt.close()

print(open(os.path.join(OUT, "key_numbers.txt"), encoding="utf-8").read())
print(f"[Done] {OUT}")