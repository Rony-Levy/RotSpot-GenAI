# RotSpot-GenAI 🍎
**Automated Apple Detection, Freshness Classification, Counting & Rotten-Percentage Estimation Using YOLOv8**

> **Course:** Computer Vision and Deep Learning  
> **Team:** Rony Levy, Noa Cohen, Lian Maor  
> **Repository:** `RotSpot-GenAI`

---

## 📌 1. Project Overview & Motivation
Manual visual inspection of apples in agricultural sorting, storage, and retail environments is labor-intensive, slow, and prone to human inconsistency—especially when distinguishing early-stage decay from minor surface blemishes across large batches.

**RotSpot-GenAI** provides an end-to-end automated computer vision pipeline built on **YOLOv8** that performs four sequential tasks on a single input image:
1. **Object Detection:** Localizes every apple in the frame with bounding boxes.
2. **Freshness Classification:** Classifies each detected apple into **Fresh Apple** (`class 0`) or **Rotten Apple** (`class 1`).
3. **Instance Counting:** Computes total apple counts per category (`Fresh`, `Rotten`, `Total`).
4. **Spoilage Rate Estimation:** Calculates the batch rotten-apple percentage:

$$\text{Rotten Apple \%} = \left(\frac{\text{Rotten Apples}}{\text{Total Apples}}\right) \times 100$$

---

## 🗂️ 2. Repository Structure
* `Presentations/Proposal-Presentation/` — Initial project proposal slides (`PDF` & `PPTX`)
* `Presentations/Mid-term-Presentation/` — Midterm progress presentation (`PDF` & `PPTX`)
* `notebooks/` — Google Colab notebooks covering data cleaning, EDA, YOLOv8 training, and evaluation
* `results/` — Validation learning curves, confusion matrix, and qualitative test predictions
* `README.md` — Full project documentation, metrics, and roadmap

---

## 📊 3. Dataset & Exploratory Data Analysis (EDA)
The dataset combines apple-only images converted into unified YOLOv8 bounding-box format from two public sources:
* **Roboflow Universe:** `fruit-basket-full` (`ali-el-kateb`)
* **GitHub:** `Healthy-Defective-Fruits` (`luischuquim`)

### Dataset Statistics & Split
* **Total Images:** `829` (standardized to `640 × 640` pixels)
* **Total Labeled Instances:** `1,906` (`1,269` Fresh Apples · `637` Rotten Apples — approx. `2:1` class ratio)
* **Data Validation:** Verified strict 1-to-1 image–label correspondence, removed non-apple annotations, and verified zero exact file duplicates via MD5 hashing.

| Split | Images | Share | Fresh Instances | Rotten Instances | Total Instances |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 581 | 70.1% | 852 | 431 | 1,283 |
| **Validation** | 165 | 19.9% | 288 | 157 | 445 |
| **Test** | 83 | 10.0% | 129 | 49 | 178 |
| **Total** | **829** | **100%** | **1,269** | **637** | **1,906** |

### Key EDA Insights
* **Class Imbalance:** Because Fresh instances outnumber Rotten instances roughly 2:1, evaluation metrics are tracked both overall and per class.
* **Near-Duplicate Scene Frames:** Perceptual similarity checks revealed near-duplicate frames captured from the same physical scenes across splits (`12/165` validation and `5/83` test images). Current metrics are therefore treated as preliminary until re-evaluated on a strictly scene-separated split.
* **Annotation Completeness:** Background apples in dense tray scenes are occasionally unannotated in the raw source and are queued for label verification.

---

## 🧠 4. Model Architecture & Training Setup
We selected **YOLOv8n** (nano) as our single-stage detector baseline to jointly solve localization, classification, and counting within CPU compute constraints.

* **Pipeline Flow:** `Input Image (640×640)` → `Resize + YOLOv8n (416×416)` → `Post-Processing (Confidence + NMS)` → `Class Assignment (Fresh / Rotten)` → `Batch Count & Rotten % Report`
* **Pretrained Weights:** Transfer learning from COCO-pretrained `yolov8n.pt`
* **Hyperparameters:** `30` epochs · batch size `4` · early stopping patience `7` · input resolution `416 × 416`
* **Data Augmentations:** Ultralytics default pipeline (mosaic, HSV color jitter, random translation, scaling, and horizontal flip)
* **Environment:** Google Colab (CPU runtime)

---

## 🚀 5. Baseline Results & Error Analysis

### Quantitative Detection & Classification Performance
Evaluated on the held-out Test Set (`83` images, `178` ground-truth apples):

| Metric | Overall Test Set | Fresh Apple (`class 0`) | Rotten Apple (`class 1`) | Validation Set (`165` imgs) |
| :--- | :---: | :---: | :---: | :---: |
| **Precision** | **99.1%** | 98.4% | 99.8% | 90.7% |
| **Recall** | **98.1%** | 98.3% | 98.0% | 77.7% |
| **mAP@50** | **98.0%** | 98.9% | 97.0% | 84.6% |
| **mAP@50–95** | **80.8%** | — | — | 62.4% |

*(Ultralytics metrics reported at the F1-optimal confidence threshold of `0.59`.)*

### Counting Accuracy & Confusion Matrix (`conf = 0.25`, `IoU = 0.45`)
* **Exact Total Count Match:** **92.8%** (`77 / 83` test images matched exact ground-truth count; `5` over-detections, `1` under-detection).
* **Zero Fresh–Rotten Confusion:** `0` Fresh apples were misclassified as Rotten, and `0` Rotten apples were misclassified as Fresh (`128/129` Fresh and `48/49` Rotten correctly detected).
* **Primary Failure Modes:**
  * *False Positives on Background (`8` boxes):* Low-confidence edge artifacts and tray reflections (`conf ≈ 0.32`).
  * *Missed Detections (`2` apples):* Heavy partial occlusion in tightly packed trays.

---

## 🛠️ 6. Roadmap to Final Submission
- [x] **Phase 1 — Data Consolidation & EDA:** Unified dataset formatting, MD5 deduplication, and class/split distribution analysis.
- [x] **Phase 2 — Baseline Model & Error Analysis:** Trained `YOLOv8n` (`416×416`), evaluated per-class mAP and counting accuracy, and categorized failure modes.
- [ ] **Phase 3 — Dataset Expansion & Label Audit:** Expand dataset with varied lighting, decay stages, and occlusions; audit unannotated background instances.
- [ ] **Phase 4 — Scene-Separated Re-Split:** Group frames by physical scene so no scene spans multiple splits, eliminating data leakage.
- [ ] **Phase 5 — Comparative Experiments:** Benchmark `416×416` vs. `640×640` input resolution and tune confidence/NMS thresholds to suppress edge false positives.
- [ ] **Phase 6 — Final Inference System & Report:** Package clean inference pipeline outputting annotated images, per-class counts, and rotten-apple percentage.
