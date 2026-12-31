# HeritageFault

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25827130.svg)](https://doi.org/10.5281/zenodo.25827130)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Training and evaluation code for the baseline models in the following manuscript, which is in preparation
and has not been peer reviewed:

> **HeritageFault: A Dataset for Damage Classification of Bracket Sets and Timber Members in Korean Heritage Buildings**
> Minjae Kwon, Yeonjun Noh, Younggil Ko, Honghyun Kim, Yumin Choi & Jungmin Han
> Manuscript in preparation
<!-- [TODO 2] After publication: journal, year and article DOI -->

HeritageFault contains 400 photographs of damaged timber members, mostly bracket sets
(*gongpo*): 350 taken at four Korean heritage buildings and 50 archival images. Each image is
labeled with one of eight damage types, with 50 images per type. This repository reproduces the
stratified 10-fold baseline results for six image-classification models
reported in the paper.

- **Dataset (figshare, CC BY 4.0):** https://doi.org/10.6084/m9.figshare.35509384 (reserved DOI; the link works once the dataset is released) <!-- [TODO 3] after the figshare release: remove the note in brackets -->
- **Code (this repository, MIT):** archived on Zenodo, https://doi.org/10.5281/zenodo.25827130

![Example images of the eight damage types](docs/sample_grid.png)

---

## Damage types

| Crack | Crushing | Damage | Deformation | Discoloration | Insectboreholes | Jointseparation | Tilting |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 |

Labeling criteria and building information are described in the dataset
README on figshare and in the paper.

---

## Repository structure

```
heritage-timber-damage-classification/
├── README.md
├── LICENSE                     # MIT
├── CITATION.cff
├── requirements.txt
├── train_eval_cv.py            # training and evaluation: 6 models, stratified 10-fold CV
├── run_experiment.py           # entry point: data check -> train_eval_cv -> make_tables_figures
├── make_tables_figures.py      # tables, metadata.csv and benchmark_folds.csv
├── make_paper_figures.py       # Figures 2-5 of the paper and agreement statistics (kappa)
├── make_gradcam.py             # Grad-CAM figure (Figure 6 of the paper)
├── docs/                       # example images shown in this README
├── data/                       # place the downloaded dataset here (not tracked)
└── results/                    # results of the experiment reported in the paper
    ├── cv_results_6models.xlsx
    ├── oof_predictions.csv
    ├── training_history.csv
    ├── checkpoint_lr_selection.csv # selected learning rates (input of make_gradcam.py)
    ├── checkpoint_folds.csv
    ├── paper_tables.xlsx
    └── gradcam/                # Figure 6: reproduction check and Grad-CAM maps (cams_fold7.npz)
```

---

## Installation

The experiments were run with:

| Item | Version |
|---|---|
| OS | Windows 11 (build 26300) |
| Python | 3.14.6 (Anaconda 2026.07) |
| PyTorch | 2.15.0+cu134 (CUDA 13.4, cuDNN 9.26) |
| timm | 1.0.31 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |

```bash
git clone https://github.com/haul1234/heritage-timber-damage-classification.git
cd heritage-timber-damage-classification
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
```

Install PyTorch and torchvision for your CUDA version from
<https://pytorch.org/get-started/locally/>, then the other packages:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions used for the paper.
Pre-trained weights are downloaded from the Hugging Face Hub by `timm` on first use.

---

## Data

1. Download `HBIM_Timber_Damage_Dataset.zip` from figshare
   (link above, once the dataset is released).
2. Unzip it into `data/`:

```
data/HBIM_Timber_Damage_Dataset/
├── images/<DAMAGE TYPE>/*.png|jpg   # CRACK, CRUSHING, ..., TILTING
├── metadata.csv
├── benchmark_folds.csv
├── repeated_spots.csv
├── README.txt
└── LICENSE.txt
```

`benchmark_folds.csv` records the split used in the paper; the training code
regenerates the same split with `StratifiedKFold` (seed 42) from the sorted
file list, so **do not rename the images**. In iteration *k*, fold *k*
(40 images, 5 per type) is the test set, fold *k*+1 is the validation set
(fold 1 when *k* = 10), and the other 8 folds (320 images) are the training set.

---

## Usage

**1. Check the data folder**

```bash
python run_experiment.py --data data/HBIM_Timber_Damage_Dataset/images --check-only
```

Checks 8 classes × 50 images, file names, unreadable files and exact duplicates,
and prints the number of images per damage type and building.

**2. Quick test run** (3 folds, 2 epochs, one learning rate; a few minutes on a GPU)

```bash
python run_experiment.py --data data/HBIM_Timber_Damage_Dataset/images --dry-run
```

Results go to `results_dryrun/` and are not meaningful; this only checks the environment.

**3. Full experiment** (9.4 h for six models on the GPU listed above)

```bash
python run_experiment.py --data data/HBIM_Timber_Damage_Dataset/images --out results
```

If the run stops, run the same command again: finished models are loaded from
`results/checkpoint_*.csv` and training continues with the remaining models
(`--no-resume` starts again). Outputs in `results/`:

| File | Content |
|---|---|
| `cv_results_6models.xlsx` | summary, per-fold results, learning-rate selection, out-of-fold class metrics, confusion matrices, statistical tests, building-bias test, near-duplicate check, image sizes, environment |
| `oof_predictions.csv` | predicted class and class probabilities for every image and model (out-of-fold) |
| `training_history.csv` | loss and accuracy per epoch for every model, fold and learning-rate candidate |
| `checkpoint_*.csv` | the same results saved after each model (used to resume); `checkpoint_preds.csv` and `checkpoint_history.csv` duplicate the two files above and are not included here |
| `run_log.txt` | console log |
| `paper_assets/` | output of `make_tables_figures.py` (below) |

**4. Tables and figures** (run automatically at the end of step 3)

```bash
python make_tables_figures.py results data/HBIM_Timber_Damage_Dataset/images
```

| Output in `results/paper_assets/` | In the paper |
|---|---|
| `paper_tables.xlsx` | values of the baseline-performance and building-bias tables |
| `metadata.csv`, `benchmark_folds.csv` | published with the dataset on figshare |
| other figures, `key_numbers.txt` | not used in the paper |

To recompute the paper's tables from the published results without training,
run this command on the `results/` folder of this repository.

**5. Figures 2–5 and agreement statistics** (no GPU needed)

```bash
python make_paper_figures.py results data/HBIM_Timber_Damage_Dataset/images
```

| Output in `results/paper_assets/` | In the paper |
|---|---|
| `Fig2_early_stopping_fold7.png` | Figure 2 (validation loss and accuracy, test fold 7) |
| `Fig3_sample_grid.png` | Figure 3 (five example images per type; needs the image folder) |
| `sample_grid.png` | smaller copy of Figure 3, shown at the top of this README |
| `Fig4_class_f1.png` | Figure 4 (F1-score by model and damage type) |
| `Fig5_pooled_confusion.png` | Figure 5 (confusion matrix pooled over the six models) |
| `agreement_statistics.txt` | Cohen's and Fleiss' kappa, joint agreement, pooled errors, accuracy by source |

To draw Figure 3 alone, run `python make_paper_figures.py --fig3 <image folder>`; the file is
written next to the script. Figure 1 is a drawn diagram.

**6. Grad-CAM figure** (Figure 6)

The final experiment did not save model weights, so `make_gradcam.py` retrains
the six models only for test fold 7, which contains the three DAS_EDD images in
the figure, with the same split, seeds and the learning rates selected in the
experiment (`results/checkpoint_lr_selection.csv`). It then compares the retrained
models' predictions for the 40 test images with `results/oof_predictions.csv`.

```bash
python make_gradcam.py --data data/HBIM_Timber_Damage_Dataset/images   # about 15-30 min on a GPU
```

For the figure in the paper, the retrained models agreed with the experiment on
40/40 test predictions. The exception was ViT-B/16 (39/40), which classified one more image
correctly than in the experiment (97.5% instead of 95.0%). The predictions for the three images
were identical for all six models (`results/gradcam/reproduction_check.csv`,
`target_predictions.csv`). The retrained weights (about 1.2 GB) are not included in this repository.
Because of GPU non-determinism, a new run may differ slightly.

To redraw the paper's Figure 6 from the saved maps without a GPU:

```bash
python make_gradcam.py --figure-only --out results/gradcam
```

The maps are qualitative and are not used to compare models (see the paper).

---

## Training setup

| Setting | Value |
|---|---|
| Input | aspect-preserving letterbox to 384 × 384, padded with ImageNet mean color |
| Normalization | pre-training statistics of each checkpoint |
| Augmentation (train only) | horizontal flip, rotation ±5°, translation ±5%, scale 0.95–1.05, brightness/contrast/saturation jitter |
| Fine-tuning | all layers, mixed precision (FP16 autocast); validation and test in FP32 |
| Optimiser | AdamW, weight decay 1 × 10⁻² (not applied to norm, bias and position-embedding parameters), gradient clipping at norm 1.0 |
| Schedule | 3-epoch warm-up, cosine decay |
| Loss | cross-entropy with label smoothing ε = 0.1 |
| Batch size / epochs | 32 / max 100, early stopping on validation loss (patience 15) |
| Learning rate | chosen per fold from {5 × 10⁻⁵, 1 × 10⁻⁴, 3 × 10⁻⁴, 1 × 10⁻³} by validation loss |
| Seed | 42 (fold *k* uses seed 42 + *k* − 1) |
| Calibration | temperature scaling fitted on the validation fold; class probabilities in `oof_predictions.csv` are calibrated, predicted labels are unchanged |

The test fold is never used for learning-rate selection or early stopping.

### Pre-trained checkpoints (timm)

| Model | timm checkpoint | Pre-training data |
|---|---|---|
| ResNet-50 | `resnet50.a1_in1k` | ImageNet-1K |
| DenseNet-121 | `densenet121.ra_in1k` | ImageNet-1K |
| EfficientNet-B4 | `tf_efficientnet_b4.ns_jft_in1k` | JFT-300M + ImageNet-1K (Noisy Student) |
| ConvNeXt-Base | `convnext_base.fb_in22k_ft_in1k_384` | ImageNet-22K → 1K |
| ViT-B/16 | `vit_base_patch16_384.augreg_in21k_ft_in1k` | ImageNet-21K → 1K |
| Swin-B | `swin_base_patch4_window12_384.ms_in22k_ft_in1k` | ImageNet-22K → 1K |

---

## Results

Mean ± SD (population SD, ddof = 0) over 10 test folds; OOF = accuracy of all 400 out-of-fold
predictions with Wilson 95% CI.

| Model | Test accuracy (%) | Macro F1 (%) | OOF accuracy [95% CI] |
|---|---|---|---|
| ResNet-50 | 94.00 ± 2.00 | 93.96 ± 2.01 | 94.00 [91.23–95.94] |
| DenseNet-121 | 93.00 ± 1.87 | 92.94 ± 1.97 | 93.00 [90.07–95.11] |
| EfficientNet-B4 | 93.75 ± 3.01 | 93.68 ± 3.06 | 93.75 [90.94–95.73] |
| ConvNeXt-Base | 93.75 ± 3.58 | 93.65 ± 3.66 | 93.75 [90.94–95.73] |
| ViT-B/16 | 94.50 ± 3.32 | 94.49 ± 3.30 | 94.50 [91.81–96.34] |
| Swin-B | 93.50 ± 4.06 | 93.50 ± 4.07 | 93.50 [90.65–95.53] |

The confidence intervals of all six models overlap, and a Friedman test
across folds showed no difference between models (χ²(5) = 1.15, p = 0.95).
Results may differ slightly on other hardware or library versions because
GPU operations are not fully deterministic.

---

## Notes on use

- **Building and scene bias:** Crack images come only from one building (DAS_EDD) and
  Discoloration images only from an archive (ANY_BIH; building not identified). Discoloration images also show
  mainly roof framing members rather than bracket sets. For an evaluation that
  is independent of the building, group the split by `building_code`
  instead of using `benchmark_folds.csv`.
- **Repeated spots:** Some spots were photographed more than once, from different angles and at different
  times. The 12 confirmed pairs, listed in `repeated_spots.csv` of the dataset, are in different folds, and
  there may be further repeated spots, so the reported accuracy may be higher than for unseen spots. For an
  evaluation on unseen spots, keep the images of each spot in the same fold.
- **File format:** 39 of the 42 JPEG images are Discoloration images.
  Converting all images to one format before training avoids format-related
  shortcuts.

---

## Citation

The paper is not yet published. Until it is, please cite the dataset and the code. The citation
of the paper will be added here when it is available.

<!-- [TODO 5] After the figshare release add year to @misc{kwon_hbim_data}; after publication change @unpublished to @article with journal, year and doi -->

```bibtex
@misc{kwon_hbim_data,
  title        = {{HeritageFault: A Dataset for Damage Classification of Bracket Sets and Timber Members in Korean Heritage Buildings}},
  author       = {Kwon, Minjae and Noh, Yeonjun and Ko, Younggil and Kim, Honghyun and Choi, Yumin and Han, Jungmin},
  howpublished = {figshare},
  doi          = {10.6084/m9.figshare.35509384},
  note         = {Dataset}
}

@software{kwon_hbim_code,
  title     = {{HeritageFault: Baseline Code for Damage Classification of Bracket Sets and Timber Members in Korean Heritage Buildings}},
  author    = {Kwon, Minjae and Noh, Yeonjun and Ko, Younggil and Kim, Honghyun and Choi, Yumin and Han, Jungmin},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25827130}
}

@unpublished{kwon_hbim_paper,
  title  = {{HeritageFault: A Dataset for Damage Classification of Bracket Sets and Timber Members in Korean Heritage Buildings}},
  author = {Kwon, Minjae and Noh, Yeonjun and Ko, Younggil and Kim, Honghyun and Choi, Yumin and Han, Jungmin},
  note   = {Manuscript in preparation}
}
```

---

## License

- **Code:** MIT License (see [LICENSE](LICENSE))
- **Dataset (images and metadata):** CC BY 4.0, distributed separately on
  figshare

## Acknowledgements

The images were collected and labeled by Yeonjun Noh and Younggil Ko, and the damage taxonomy was developed by
Honghyun Kim (Mirae Architects and Planners).
This research was supported by the National Research Institute of Cultural Heritage (NRICH), Korea Heritage Service, Republic of Korea,
through the R&D program "Development of preservation and management technologies for national heritage in
response to climate change" (project title: "Development and Demonstration of an Automated
Restoration Process System Linked with Heritage Building Information Modeling for Climate Damage Recovery";
grant no. RS-2026-25530885).

## Contact

Jungmin Han (corresponding author): jhan@yonsei.ac.kr
