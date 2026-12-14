# Medical Image Segmentation Pipeline on Small Datasets: A Comparative Study of 6 Models

This repository contains the complete pipeline, dataset splits, and Jupyter Notebook for evaluating how **6 different segmentation architectures** perform on a small medical imaging dataset under various hyperparameter configurations. 

---

## 📂 Dataset Overview & Structure

The dataset consists of **275 total images** partitioned without data leakage based on `image_id`. 

* **Training Set (`train`):** 209 images
* **Validation Set (`val`):** 34 images
* **Test Set (`test`):** 32 images

### `split.csv` Schema
The dataset partitioning and metadata are managed via `split.csv`, which contains the following columns:
* `image_id`: Unique identifier for each image (used as the primary key for splitting to prevent leakage).
* `group`: Assigned dataset partition (`train`, `val`, or `test`).
* `positive`: Binary/categorical indicator denoting the presence of the target segmentation mask/pathology.
* `old_split`: Reference to the original dataset split prior to re-partitioning.
* `annotator`: Identifier for the medical annotator who labeled the mask.
* `path`: Relative file path to the input image.
* `mask_path`: Relative file path to the corresponding ground-truth segmentation mask.

---

## 🚀 How to Use This Repository

You can run this project locally on your machine or directly in the cloud using Google Colab.

### Option 1: Run Locally (VS Code / Jupyter Notebook)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RMRM01/pipeline-with-small-dataset-for-medical-image-segmentation-with-6-different-model.git
   cd pipeline-with-small-dataset-for-medical-image-segmentation-with-6-different-model
   ```
2. **Install dependencies:**
   Ensure you have Python 3.8+ and PyTorch/TensorFlow installed along with standard data science and segmentation libraries (`numpy`, `pandas`, `opencv-python`, `scikit-learn`, `matplotlib`, `segmentation-models-pytorch`, etc.).
3. **Launch and Run:**
   * Open the `.ipynb` notebook file in **VS Code** or **Jupyter Notebook**.
   * Verify that the file paths in the notebook match your local directory structure.
   * Run all cells one by one (or click **Run All**) to execute data loading, training, evaluation, and visualization.

### Option 2: Run in Google Colab (Recommended for GPU Access)

1. **Copy the Dataset to Your Google Drive:**
   * Access the pre-uploaded dataset folder here: **[Google Drive Dataset Folder](https://drive.google.com/drive/folders/1T9vWZD2PY3prvAq-yuP7ksi4TzPpvLRH?usp=sharing)**
   * Make a copy or add a shortcut of this folder into your own Google Drive (`My Drive`).
2. **Open the Notebook in Colab:**
   * Upload the `.ipynb` notebook from this repository to Google Colab (or open it directly via GitHub in Colab).
   * Change the runtime type to GPU (`Runtime` $\rightarrow$ `Change runtime type` $\rightarrow$ `T4 GPU`).
3. **Mount Drive & Execute:**
   * Run the Google Drive mounting cell at the top of the notebook to link your Drive.
   * Ensure the dataset path points to the folder you copied into your Drive.
   * Click **Runtime $\rightarrow$ Run all** to execute the entire pipeline.

---

## 🧠 Models Evaluated & Architectural Rationale

Working with small medical datasets ($N < 300$) presents unique challenges, primarily overfitting and difficulty capturing fine-grained boundary details. We selected 6 distinct architectures to evaluate different inductive biases, multi-scale feature extraction methods, and decoder designs:

1. **U-Net**
   * **Why it was chosen:** The gold-standard baseline for biomedical image segmentation. Its symmetric encoder-decoder structure with skip connections preserves high-resolution spatial features, making it highly effective even when training data is scarce.
2. **U-Net++ (Nested U-Net)**
   * **Why it was chosen:** Replaces plain skip connections with nested, dense skip pathways. This reduces the semantic gap between the feature maps of the encoder and decoder, helping the model capture finer boundary details on complex anatomical structures.
3. **Attention U-Net**
   * **Why it was chosen:** Integrates Attention Gates (AGs) into the skip connections. On small datasets, models can easily get distracted by background noise; attention mechanisms suppress irrelevant regions and highlight salient target features automatically.
4. **FPN (Feature Pyramid Network)**
   * **Why it was chosen:** Originally designed for object detection, FPN constructs a multi-scale feature pyramid with strong semantics at all scales. It tests whether lightweight top-down pathways with lateral connections generalize better than heavy symmetric decoders on small sample sizes.
5. **PSPNet (Pyramid Scene Parsing Network)**
   * **Why it was chosen:** Utilizes a Pyramid Pooling Module to aggregate global context information at multiple scales. This helps evaluate how global contextual awareness impacts segmentation accuracy when local training examples are limited.
6. **DeepLabV3+**
   * **Why it was chosen:** Combines Atrous Spatial Pyramid Pooling (ASPP) with a sharp encoder-decoder structure. ASPP captures multi-scale context using dilated convolutions without losing spatial resolution, testing whether dilated receptive fields outperform standard pooling on small medical datasets.

*(Note: If you used specific variants like ResUNet, TransUNet, or MAnet instead of any of the above, simply swap the titles in this list!)*

---

## ⚙️ Hyperparameters Explored

To find the optimal training regime for a small dataset and prevent overfitting, the following hyperparameter search space was explored across the models:

* **Input Image Resolution:** `[e.g., 256x256, 512x512]`
* **Loss Functions:** `[e.g., Dice Loss, Binary Cross-Entropy (BCE), BCE + Dice Combo Loss, Focal Loss]`
* **Optimizers:** `[e.g., Adam, AdamW, SGD with Momentum]`
* **Learning Rates:** `[e.g., 1e-3, 1e-4, 5e-5]` with `[e.g., ReduceLROnPlateau / CosineAnnealingLR]` schedulers
* **Batch Size:** `[e.g., 4, 8, 16]` (Smaller batch sizes often act as implicit regularizers on small datasets)
* **Epochs & Early Stopping:** `[e.g., 50 - 100 epochs with patience=15]`
* **Data Augmentations:** `[e.g., Random Horizontal/Vertical Flips, Random Rotation, Elastic Transform, Brightness/Contrast adjustments]`
* **Encoder Backbones (if applicable):** `[e.g., ResNet34, EfficientNet-B0, MobileNetV2]`

---

## 📊 Experimental Results (Test Set: $N = 32$)

The table below summarizes the best-performing hyperparameter configuration for each architecture evaluated on the unseen test split (`test = 32` images).

*(Note: Fill in your exact numbers from your notebook's final evaluation cell below)*

| Model Architecture | Best Hyperparameters (LR / Loss / Batch) | Accuracy | Precision | Recall | Dice / F1-Score | IoU (Jaccard) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. U-Net** | `LR: 1e-4 \| Dice+BCE \| BS: 8` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| **2. U-Net++** | `LR: 1e-4 \| Dice+BCE \| BS: 8` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| **3. Attention U-Net** | `LR: 1e-4 \| Dice+BCE \| BS: 8` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| **4. FPN** | `LR: 1e-4 \| Dice+BCE \| BS: 8` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| **5. PSPNet** | `LR: 1e-4 \| Dice+BCE \| BS: 8` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |
| **6. DeepLabV3+** | `LR: 1e-4 \| Dice+BCE \| BS: 8` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` | `0.XXXX` |

### Key Takeaways & Observations
* **Best Overall Architecture:** `[Insert which model achieved the highest Recall/Dice and why, e.g., Attention U-Net handled small foreground regions best without false positives.]`
* **Impact of Hyperparameters:** `[Insert brief note, e.g., Combining Dice + BCE loss significantly improved Recall compared to standard BCE alone, while lower learning rates (1e-4) stabilized training on the 209 training samples.]`