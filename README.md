# Medical Image Segmentation on Small Datasets: A Universal Benchmark of 6 Models

A single Jupyter notebook (`universal_segmentation_benchmark.ipynb`) that trains and compares **six segmentation models** on a small medical dataset, with a learning-rate sweep, leakage-safe splitting, metrics, plots and a final comparison dashboard.

It ships with a dermoscopy dataset (pigment-network segmentation, 275 images), but it works on **your own images and masks** too: you describe your dataset once in a settings cell and the notebook does the rest. It supports any binary segmentation task (one object class vs. background).

## Contents

1. [Dataset provided with this repository](#dataset-provided-with-this-repository)
2. [Models and rationale](#models-and-rationale)
3. [What you need to use your own data](#what-you-need-to-use-your-own-data)
4. [Quick start](#quick-start)
5. [Settings reference](#settings-reference)
6. [Recipes: how to set it for your case](#recipes-how-to-set-it-for-your-case)
7. [What the notebook does, step by step](#what-the-notebook-does-step-by-step)
8. [Hyperparameters explored](#hyperparameters-explored)
9. [Metrics](#metrics)
10. [Outputs](#outputs)
11. [Experimental results](#experimental-results)
12. [Troubleshooting](#troubleshooting)
13. [Limitations and good practice](#limitations-and-good-practice)
14. [References](#references)

---

## Dataset provided with this repository

The dataset has **275 images**, split so that no `image_id` appears in more than one split:

| Split | Images |
|---|---|
| Train | 209 |
| Validation | 34 |
| Test | 32 |

Images are 1024 x 1024. Masks are black/red images (non-black pixels = object). Negative images (no target structure) have a blank mask.

**Download:** [Google Drive dataset folder](https://drive.google.com/drive/folders/1T9vWZD2PY3prvAq-yuP7ksi4TzPpvLRH?usp=sharing). Copy it into your own Google Drive (`My Drive`) before using it in Colab.

### `split.csv` schema

<!-- CHECK before publishing: confirm which column holds train/val/test in the released CSV (the notebook defaults use `old_split`) and what `group` means. -->

| Column | Meaning |
|---|---|
| `image_id` | Unique id of each image (also the key used to avoid leakage). |
| `path` | Path of the input image, relative to the dataset root. |
| `mask_path` | Path of the ground-truth mask, relative to the dataset root. Backslashes are fixed automatically. |
| `old_split` | `train` / `val` / `test` partition used by the notebook (`SPLIT_COL`). |
| `positive` | Whether the target structure is present in the image (1 = positive, 0 = negative). |
| `annotator` | Identifier of the person who drew the mask. |
| `group` | Group label shipped with the dataset (not required by the notebook). |

The relative paths start with the dataset folder name (for example `student_dermoscopy_segmentation_dataset_v1_1024_separated/...`), so `ROOT_DIR` must be the folder **that contains** that directory.

---

## Models and rationale

Small medical datasets (N < 300) make overfitting and fine boundary detail the main problems. The six models cover different inductive biases:

| Key (`MODELS_TO_RUN`) | Model | Why it is included |
|---|---|---|
| `unet_resnet34` | U-Net, ResNet-34 encoder | The standard baseline for biomedical segmentation. Symmetric encoder-decoder with skip connections keeps high-resolution detail, which works with little data. **Train it first** (the box model needs it). |
| `unetpp_resnet34` | U-Net++, ResNet-34 | Nested, dense skip pathways reduce the semantic gap between encoder and decoder, which helps thin structures and boundaries. |
| `deeplabv3plus_resnet34` | DeepLabV3+, ResNet-34 | Atrous spatial pyramid pooling captures multi-scale context with dilated convolutions; tests whether large receptive fields help. Tends to give coarser masks. |
| `segformer_mit_b1` | SegFormer, MiT-B1 | Transformer encoder with global self-attention and multi-scale features; tests whether global context helps for texture-like targets. |
| `dermosegdiff_resnet34` | Simplified DermoSegDiff-style diffusion model | Tests a diffusion approach in a low-data regime. Reduced resolution and few timesteps; **not** the official implementation. |
| `box_medsam_resnet34` | Box-prompted U-Net adapter (MedSAM-style) | Takes the image plus a bounding-box prompt. At test time the boxes come from the trained U-Net, so there is no ground-truth leakage. |

All standard models use pretrained ImageNet encoders (`USE_PRETRAINED = True`), the loss $\mathcal{L} = \mathrm{BCE} + \mathrm{Dice\ loss}$ and the AdamW optimizer.

The diffusion model uses a boundary-weighted noise-prediction loss plus a Dice term:

$$
\mathcal{L}_{\text{diff}} = \frac{1}{N}\sum_{p} w_p \,\lVert \hat{\epsilon}_p - \epsilon_p \rVert^2 \;+\; 0.5\,\mathcal{L}_{\text{Dice}}(\hat{x}_0),
\qquad w_p = 1 + 3\cdot \text{edge}_p
$$

where $\text{edge}_p$ is 1 on the mask boundary and 0 elsewhere.

---

## What you need to use your own data

1. **A GPU** (Google Colab free T4 is enough; CPU works but is very slow). Python 3.9 or newer.
2. **A folder** with your images and masks.
3. **A CSV** (`split.csv` or `metadata.csv`) with one row per image and at least:
   - a column with the **image path**,
   - a column with the **mask path**.

Mask format: any image where **non-black pixels mean "object"**. Black/red, black/white and 0/255 masks all work. An **empty mask-path cell** is treated as a negative image (blank mask).

Example CSV:

| image_id | path | mask_path | patient_id | split |
|---|---|---|---|---|
| IMG_001 | images/IMG_001.jpg | masks/IMG_001.png | P01 | train |
| IMG_002 | images/IMG_002.jpg | *(empty)* | P02 | val |

Paths may be relative to `ROOT_DIR` or absolute. Windows backslashes (`\`) are converted to `/` automatically.

---

## Quick start

Edit **only the settings cell (cell 2)**, then run all cells from top to bottom. See the [settings reference](#settings-reference).

### Option 1: Google Colab (recommended, free GPU)

1. Copy your dataset (or the [provided dataset](#dataset-provided-with-this-repository)) into your Google Drive.
2. Open the notebook in Colab (upload it, or open it from GitHub).
3. Set the runtime to GPU: `Runtime` -> `Change runtime type` -> `T4 GPU`.
4. In cell 2 set `ROOT_DIR = "/content/drive/MyDrive/<your_folder>"` and the other settings. Drive is mounted automatically when `ROOT_DIR` starts with `/content/drive`.
5. Run `Runtime` -> `Run all`.

### Option 2: Run locally (VS Code / Jupyter)

1. Clone the repository:
   ```bash
   git clone https://github.com/RMRM01/pipeline-with-small-dataset-for-medical-image-segmentation-with-6-different-model.git
   cd pipeline-with-small-dataset-for-medical-image-segmentation-with-6-different-model
   ```
2. Install PyTorch for your system from [pytorch.org](https://pytorch.org/get-started/locally/) and Jupyter. The notebook installs the other libraries itself (`albumentations`, `segmentation-models-pytorch`, `matplotlib`, `numpy`, `pandas`, `pillow`) while `INSTALL_PACKAGES = True`.
3. Set `ENVIRONMENT = "local"` and `ROOT_DIR` to your dataset folder, for example `"C:/data/my_dataset"` or `"./my_dataset"`.
4. Open the notebook and run all cells.

Prefer typing the values instead of editing code? Set `INTERACTIVE_SETUP = True`; the setup cell then asks for the main values when you run it.

The first run downloads ImageNet weights, so it needs internet (or set `USE_PRETRAINED = False`).

---

## Settings reference

### Environment and location

| Variable | Meaning | Example |
|---|---|---|
| `ENVIRONMENT` | `"auto"` detects Colab; or force `"colab"` / `"local"`. | `"auto"` |
| `INTERACTIVE_SETUP` | `True`: notebook prompts for the main values. `False`: uses the values in the cell. | `False` |
| `ROOT_DIR` | Folder that contains your images, masks and CSV. Relative paths in the CSV are resolved from here. | `"/content/drive/MyDrive/data"` |
| `DATASET_ZIP` | Optional path to a `.zip` of the dataset; extracted into `ROOT_DIR`. `None` to skip. | `None` |
| `METADATA_FILE` | Name (or path) of your CSV, relative to `ROOT_DIR`. | `"split.csv"` |
| `OUTPUT_DIR` | Where results go. `None` = `ROOT_DIR/benchmark_lr_sweep`. | `None` |
| `INSTALL_PACKAGES` | `True`: `pip install` the libraries. Set `False` if already installed. | `True` |

### CSV columns

| Variable | Meaning | Example |
|---|---|---|
| `IMAGE_PATH_COL` | Column holding the image file path. | `"path"` |
| `MASK_PATH_COL` | Column holding the mask file path. Empty cell = negative (blank mask). | `"mask_path"` |
| `IMAGE_ID_COL` | Column with a **unique** id per image. `None` = use the image file name. | `"image_id"` |
| `SUBTYPE_COL` | Optional column (a class, subtype, or annotator). If set, test Dice is also reported per value. `None` to skip. | `None` |

### Train / validation / test split

| Variable | Meaning |
|---|---|
| `HAS_SPLIT_COLUMN` | `True`: your CSV already says which rows are train/val/test (used as is). `False`: the notebook creates the split. |
| `SPLIT_COL` | *(only if `HAS_SPLIT_COLUMN = True`)* Name of the split column. |
| `SPLIT_VALUES` | *(only if `HAS_SPLIT_COLUMN = True`)* Maps the notebook's names to **your** names, e.g. `{"train": "training", "val": "validation", "test": "testing"}`. Use `None` for `val` if your CSV has no validation rows; 15% of the training groups are then carved out. A value can also be a list: `{"train": ["train", "train_extra"], ...}`. |
| `SPLIT_RATIOS` | *(only if `HAS_SPLIT_COLUMN = False`)* Fractions for train, val, test. Must sum to 1. Default `(0.70, 0.15, 0.15)`. |
| `GROUP_COL` | **Leakage control.** Rows with the same value in this column always stay in the same split (same patient, same lesion, same original photo...). `None` = each image is its own group. |
| `STRATIFY_COL` | *(only for the automatic split)* Keeps the class balance similar across splits. `"auto"` = object present / absent, read from the masks; or a column name (for example `"positive"`); or `None`. |

> **Why `GROUP_COL` matters:** if images of the same patient (or augmented copies of the same image) land in both train and test, the test score is inflated and meaningless. Always set `GROUP_COL` when your data has such repeats. If you supply your own split column, the notebook only **checks** and warns about groups that cross splits; it does not change your split.

### Training

| Variable | Meaning | Default |
|---|---|---|
| `IMG_SIZE` | Images and masks are resized to `IMG_SIZE` x `IMG_SIZE` (bilinear for images, nearest-neighbour for masks). Use a multiple of 32. | `512` |
| `USE_PRETRAINED` | Use ImageNet pretrained encoders. | `True` |
| `SEED` | Random seed (split, initialisation, shuffling). | `42` |
| `BATCH_SIZE` | Images per step. Reduce if the GPU runs out of memory. | `4` |
| `MAX_EPOCHS` | Epochs per run. | `40` |
| `NUM_WORKERS` | Data-loading processes. `0` is safest; try `2` on Colab. | `0` |
| `CONFIDENCE_THRESHOLD` | Probability above which a pixel is called "object". | `0.50` |
| `LR_VALUES` | Learning rates swept for **every** model. | `[1e-4, 3e-4, 1e-3]` |
| `WEIGHT_DECAY` | AdamW weight decay. | `1e-4` |
| `EARLY_STOP_ENABLED` | Stop a run when validation Dice stops improving. | `False` |
| `EARLY_STOP_PATIENCE` | Epochs without meaningful gain before stopping. | `20` |
| `EARLY_STOP_MIN_DELTA_PCT` | Minimum relative Dice gain (%) that counts as improvement. | `0.1` |
| `EARLY_STOP_WARMUP_EPOCHS` | Early epochs ignored by the stopping rule. | `10` |
| `MODELS_TO_RUN` | List of model keys to train and test (see [Models](#models-and-rationale)). | all six |
| `SKIP_IF_TRAINED` | Skip a run if its checkpoint exists (resume after a disconnect). | `True` |

### Diffusion model

| Variable | Meaning | Default |
|---|---|---|
| `DIFF_SIZE` | Resolution the diffusion model works at (results are resized back). | `256` |
| `DIFF_TIMESTEPS` | Number of noise steps in the schedule. | `200` |
| `DIFF_VAL_STEPS` / `DIFF_TEST_STEPS` | Sampling steps during validation / test. | `8` / `15` |
| `DIFF_TEST_ENSEMBLE` | Number of samples averaged at test time. | `3` |

---

## Recipes: how to set it for your case

**1. Reproduce our experiment on the provided dataset.**

```python
ROOT_DIR = "/content/drive/MyDrive/<folder containing the dataset directory and split.csv>"
METADATA_FILE = "split.csv"
IMAGE_PATH_COL, MASK_PATH_COL, IMAGE_ID_COL = "path", "mask_path", "image_id"
HAS_SPLIT_COLUMN = True
SPLIT_COL = "old_split"
SPLIT_VALUES = {"train": "train", "val": "val", "test": "test"}
IMG_SIZE = 1024            # native resolution; 512 is about 4x faster
SUBTYPE_COL = "annotator"  # optional: test Dice per annotator
```

**2. My CSV already has a split column (`"subset"` with `training`, `validation`, `testing`).**

```python
HAS_SPLIT_COLUMN = True
SPLIT_COL = "subset"
SPLIT_VALUES = {"train": "training", "val": "validation", "test": "testing"}
GROUP_COL = "patient_id"      # to get a leakage warning if patients cross splits
```

**3. My CSV has no split; several images per patient.**

```python
HAS_SPLIT_COLUMN = False
SPLIT_RATIOS = (0.70, 0.15, 0.15)
GROUP_COL = "patient_id"      # whole patients go to one split
STRATIFY_COL = "auto"         # balanced positives / negatives
```

**4. My CSV has no split and every image is independent.**

```python
HAS_SPLIT_COLUMN = False
GROUP_COL = None
```

**5. I only have train and test, no validation.**

```python
SPLIT_VALUES = {"train": "train", "val": None, "test": "test"}
```

**6. My CSV lists only file names, not folders.**
Build the full relative path in pandas before saving the CSV (for example `df["path"] = "images/" + df["file"]`). The notebook joins `ROOT_DIR` with the path in the column.

**7. Some images have no object (negatives) and no mask file.**
Leave the `MASK_PATH_COL` cell empty for those rows. They become all-black masks.

**8. Small GPU / out-of-memory errors.**

```python
IMG_SIZE = 256
BATCH_SIZE = 2
```

**9. Quick test before a long run.**

```python
MAX_EPOCHS = 2
LR_VALUES = [3e-4]
MODELS_TO_RUN = ["unet_resnet34"]
```

**10. Run without internet (no pretrained weights).**

```python
USE_PRETRAINED = False
```

---

## What the notebook does, step by step

1. **Setup:** detects Colab or local, mounts Drive if needed, installs libraries, builds paths.
2. **Load the CSV:** checks that every column you named exists (and lists the available ones if not).
3. **Clean paths:** converts `\` to `/`, resolves relative paths against `ROOT_DIR`.
4. **Drop missing files:** rows whose image or mask is missing are removed and saved in `removed_rows_missing_files.csv`.
5. **Split:** uses your split column, or creates a group-aware, stratified split. Asserts that train, val and test are all non-empty.
6. **Leakage check and summary table:** reports groups present in more than one split and the number of positive and negative images per split.
7. **Data loading:** resizes, converts masks to 0/1 (any non-black pixel = object), applies flips and 90-degree rotations to the training set only, normalises with ImageNet statistics.
8. **Training sweep:** for each model and each learning rate, trains with AdamW, keeps the checkpoint with the best **validation Dice**, and logs history.
9. **Testing:** reloads each saved checkpoint and evaluates on the untouched test set, with plots and overlays.
10. **Dashboard:** compares all models and learning rates.

---

## Hyperparameters explored

Only the **learning rate** is swept (three values per model). Everything else is fixed by default, and you can change any of it in the settings cell.

| Setting | Value used | Variable |
|---|---|---|
| Learning rate (swept) | `1e-4`, `3e-4`, `1e-3` | `LR_VALUES` |
| Optimizer | AdamW (decoupled weight decay), no LR scheduler | `WEIGHT_DECAY = 1e-4` |
| Loss | BCE + Dice (diffusion: boundary-weighted noise MSE + 0.5 Dice) | fixed in code |
| Batch size | 4 | `BATCH_SIZE` |
| Epochs | 40 maximum; early stopping optional | `MAX_EPOCHS`, `EARLY_STOP_*` |
| Input resolution | 512 default (1024 = native); diffusion model at 256 | `IMG_SIZE`, `DIFF_SIZE` |
| Augmentation | Horizontal flip, vertical flip, 90-degree rotation (p = 0.5 each), training set only | fixed in code |
| Encoder | ResNet-34 (MiT-B1 for SegFormer), ImageNet pretrained | `USE_PRETRAINED` |
| Decision threshold | 0.5 | `CONFIDENCE_THRESHOLD` |
| Seed | 42 (one seed per run) | `SEED` |

---

## Metrics

Let $P$ be the predicted mask and $G$ the ground truth.

$$
\mathrm{Dice} = \frac{2\,|P \cap G|}{|P| + |G|} = \frac{2\,TP}{2\,TP + FP + FN},
\qquad
\mathrm{IoU} = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}
$$

$$
\mathrm{Precision} = \frac{TP}{TP + FP},
\qquad
\mathrm{Recall} = \frac{TP}{TP + FN}
$$

- **Dice, IoU, precision, recall** are computed **on positive images only** (images with a non-empty ground-truth mask). For an empty ground-truth mask, Dice is undefined (or 0 if anything is predicted).
- **Negative specificity** (`test_neg_spec_pct`) = percentage of negative images where the model predicts **zero** object pixels. `test_avg_fp_px` is the mean number of false-positive pixels on negative images.
- **Accuracy** is pixel-level and dominated by background; do not use it to rank models.
- **AUC-ROC and AUC-PR** are pixel-level, computed from 1000-bin probability histograms (memory-safe).
- Dice ignores true negatives, so a large background does not inflate it, unlike accuracy.

---

## Outputs

Everything is written to `ROOT_DIR/benchmark_lr_sweep/` (or `OUTPUT_DIR`):

| File / folder | Content |
|---|---|
| `split_used.csv` | The exact split used (share this for reproducibility). |
| `run_config.json` | All settings of the run. |
| `removed_rows_missing_files.csv` | Rows dropped because a file was missing. |
| `<model_key>/lr_<value>/best_weights.pt` | Best checkpoint (by validation Dice). |
| `<model_key>/lr_<value>/history.csv` | Per-epoch loss and validation metrics. |
| `<model_key>/*.png` | Training curves, ROC/PR, confusion matrices, test metric bars, overlays, Dice histogram. |
| `all_models_lr_comparison.csv` | One row per model and learning rate (test metrics). |
| `master_lr_sensitivity.png`, `master_best_models.png` | Final comparison plots. |

---

## Experimental results

Test set: 32 images. The numbers come from `all_models_lr_comparison.csv`; pick each model's best learning rate by **validation** Dice (`best_val_f1`) and report that run's test scores.

| Model | Best LR | Dice | IoU | Precision | Recall | Neg. specificity (%) | AUC-PR |
|---|---|---|---|---|---|---|---|
| U-Net (ResNet-34) | - | - | - | - | - | - | - |
| U-Net++ (ResNet-34) | - | - | - | - | - | - | - |
| DeepLabV3+ (ResNet-34) | - | - | - | - | - | - | - |
| SegFormer (MiT-B1) | - | - | - | - | - | - | - |
| DermoSegDiff-style (ResNet-34) | - | - | - | - | - | - | - |
| Box-prompted adapter (ResNet-34) | - | - | - | - | - | - | - |

**Key observations** *(fill in after running)*: best overall model, effect of the learning rate, behaviour on negative images, and differences between atypical and typical cases if you use `SUBTYPE_COL`.

---

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `These columns are not in your CSV: [...]` | A column name in the settings cell is misspelled. The message lists the real columns. |
| `Metadata CSV not found` | Check `ROOT_DIR` and `METADATA_FILE`. On Colab, make sure Drive is mounted. |
| Many rows dropped for missing files | The paths in the CSV do not match the folder layout (folder name, case, extension, `.jpg` vs `.png`, or the wrong `ROOT_DIR` level). Open `removed_rows_missing_files.csv` and compare with the real files. |
| `The 'val' split is empty` | A value in `SPLIT_VALUES` does not match your CSV. The notebook prints the values it found. |
| `WARNING - DATA LEAKAGE` | The same group appears in more than one split. Fix your split column or choose a better `GROUP_COL`. |
| `IMAGE_ID_COL must be unique` | Duplicate ids. Use another column or `None`. |
| CUDA out of memory | Lower `BATCH_SIZE` and/or `IMG_SIZE`. |
| Colab disconnected mid-run | Run the cells again; finished runs are skipped (`SKIP_IF_TRAINED = True`). |
| Box model prints an "oracle boxes" warning | `unet_resnet34` was not trained first. Run it before the box model. |
| Diffusion results are speckled or unstable | Expected with small data and this simplified setup. Diffusion models need far more training steps; use more epochs, and judge by validation Dice, not by loss. |

---

## Limitations and good practice

- **Compare models fairly:** only compare models evaluated on the **same test images and masks**. Comparing scores across different datasets or mask definitions does not show which is better.
- **One seed, small test set:** with about 30 test images, one hard image can change the mean Dice by about 0.03. Differences of about 0.02 are within noise. Repeat with several seeds before claiming a winner.
- **Choose the learning rate on validation, not test.** The dashboard picks the best run by test Dice for convenience; for a clean report use `best_val_f1` and report that run's test score.
- **Loss is not comparable across models.** Diffusion loss measures noise prediction at random noise levels; compare models by Dice, not by loss.
- **Annotation quality limits the score.** Masks were drawn by several annotators without prior experience, expert review or an agreement check, so label noise is likely, especially at fuzzy borders. Use `SUBTYPE_COL = "annotator"` to see whether results differ by annotator.
- **Fuzzy or multi-region targets are harder.** Thin textures and masks made of several separate regions usually score lower than one compact object.
- The diffusion model here is a **simplified re-implementation inspired by DermoSegDiff** (Bozorgpour et al., 2023), not the authors' code, and the box-prompted model is a MedSAM-style adapter, not MedSAM itself.

---

## References

- Ronneberger et al., *U-Net*, MICCAI 2015.
- Zhou et al., *UNet++*, DLMIA 2018.
- Chen et al., *DeepLabV3+*, ECCV 2018.
- Xie et al., *SegFormer*, NeurIPS 2021.
- Bozorgpour et al., *DermoSegDiff*, MICCAI Workshop 2023 ([arXiv 2308.02959](https://arxiv.org/abs/2308.02959)).
- Ma et al., *Segment Anything in Medical Images (MedSAM)*, Nature Communications 2024.
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization (AdamW)*, ICLR 2019.
- Milletari et al., *V-Net*, 3DV 2016 (Dice loss).
