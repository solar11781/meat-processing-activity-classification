# Activity Classification from Body‑Worn Sensors

## Overview
This project builds a **two‑class activity classifier** (_boning_ vs _slicing_) from **body‑worn accelerometer signals**. It implements a complete pipeline: **signal composition → data pre-processing and feature computation → model training & evaluation**.


- **Goal:** Distinguish between _boning_ and _slicing_ using features derived from 3‑axis acceleration signals.
- **Sensors used (for this project):** **Right Upper Leg** and **Left Upper Leg** (X, Y, Z axes for each), plus a frame index.
- **Sampling & windowing:** Data are recorded as **1‑second frames**; features are computed over **1‑minute windows (60 frames)**.

> **Note:** The dataset used in this task was originally collected for a funded research project by Australian Meat processor Corporation. This dataset is **not shareable to others or any public domain** so **no data files** are included

---

## Dataset

- **Acquisition:** Body‑worn sensors placed across the body captured 3‑axis accelerations.
- **Full capture (original source):** 17 sensors → **22 body positions** → X, Y, Z per position (**66 columns**) recorded as **1‑second frames**.
- **Two data files:** one per activity (**boning** and **slicing**). 60 frames ≈ 1 minute.

### Data Interface (expected columns)

- `frame` – sequential frame index (1 row ≈ 1 second)
- **Right Upper Leg:** `x_right_upper_leg`, `y_right_upper_leg`, `z_right_upper_leg`
- **Left Upper Leg:** `x_left_upper_leg`, `y_left_upper_leg`, `z_left_upper_leg`
- `class` – activity label (`0` = boning, `1` = slicing)

> Only the two upper‑leg sensors and the class label are used in this project.

---

## Feature Engineering

### 1) Composite signals (computed per frame)
For **each leg** (right & left), derive 6 composite channels:
- **RMS** of (x,y), **RMS** of (y,z), **RMS** of (z,x), and **RMS** of (x,y,z)
- **Roll** = `180 * atan2(y, sqrt(x^2 + z^2)) / π`
- **Pitch** = `180 * atan2(x, sqrt(y^2 + z^2)) / π`

This adds **12 columns** (6 per leg). With the original 6 axes plus `frame` and `class`, the merged table has **20 columns**.

### 2) Per‑minute statistical features
Group consecutive **60 frames** (≈ 1 minute) and compute, for **each of the 18 signal columns** (all except `frame` and `class`):
- **Mean**, **Standard deviation**, **Min**, **Max**, **Area Under Curve (AUC)**, **Peaks count**

This creates **18 × 6 = 108 features** per minute for modeling.

---

## Modeling

Trained **Support Vector Machine (SVM)** classifiers under multiple settings on the 108‑feature dataset and compared them to other learners.
Evaluation used a **70/30 train/test split** and **10‑fold cross‑validation**.

SVM settings:
1. Original features
2. With hyperparameter tuning
3. With feature selection (top‑k) + tuning
4. With PCA (10 principal components) + tuning

Also benchmarked **SGD**, **RandomForest**, and **MLP** using the original features.

---

## Results

### SVM variants
| Setting                              | Train/Test | 10‑Fold CV |
| ------------------------------------ | :--------: | :--------: |
| Original features                    | **79.50%** | **77.69%** |
| With hyperparameter tuning              |   77.29%   |   75.19%   |
| With feature selection (top‑k) + tuning |   77.29%   |   75.19%   |
| With PCA (10 PCs) + tuning              |   77.29%   |   75.19%   |

**Best SVM:** the **original‑features SVM** (no extra tuning/selection/PCA).

### Model comparison (original features)
| Model            | Train/Test | 10‑Fold CV |
| ---------------- | :--------: | :--------: |
| **RandomForest** | **86.43%** | **85.43%** |
| SVM              |   79.50%   |   77.69%   |
| MLP              |   70.91%   |   69.94%   |
| SGD              |   67.04%   |   68.78%   |

**Overall best:** **RandomForest** achieved the highest performance in the benchmarks.

---


## Installation & Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/solar11781/meat-processing-activity-classification.git
   cd meat-processing-activity-classification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook**
   - Open `meat-processing-activity-classification.ipynb` in Jupyter Notebook or VS Code.
   - Execute cells to reproduce feature generation, training, and evaluation.
