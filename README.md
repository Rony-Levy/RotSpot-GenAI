# RotSpot-GenAI

One image of apples in, fresh vs. rotten detections, per-class counts, and spoilage percentage out.

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Rony Levy, Noa Cohen, Lian Maor.

## Why

Visual inspection of apple batches for spoilage is slow, subjective, and difficult to scale.
This project automates apple detection, freshness classification, counting, and batch spoilage rate estimation from a single image.

| | |
|---|---|
| Input | One RGB image containing one or multiple apples (`640 × 640` pixels, resized internally to `416 × 416` for inference) |
| Output | Bounding boxes labeled `Fresh` or `Rotten`, per-class counts (`Fresh`, `Rotten`, `Total`), and rotten-apple percentage |
| Learning task | Multi-object detection and binary classification (`Fresh Apple` vs. `Rotten Apple`) |
| Research question | Can a lightweight single-stage detector (`YOLOv8n`) trained on consolidated public apple datasets accurately localize, classify, and count fresh vs. rotten apples in multi-apple scenes? |

## Pipeline

1. **Preprocessing.** Input images (`640 × 640`) are resized to `416 × 416` with normalized pixel intensities.
2. **Detection & Classification.** `YOLOv8n` (pretrained on COCO, fine-tuned on our 2-class apple dataset) predicts bounding boxes and class probabilities simultaneously.
3. **Post-Processing.** Confidence filtering (`conf ≥ 0.25` for counting; F1-optimal `0.59` for Ultralytics P/R evaluation) and Non-Maximum Suppression (`IoU = 0.45`) remove duplicate boxes.
4. **Counting & Spoilage Calculation.** Detections are aggregated per class to report batch spoilage rate:

$$\text{Rotten Apple \%} = \left(\frac{\text{Rotten Apples}}{\text{Total Apples}}\right) \times 100$$

## Data

| Set | What | Labels | Sources |
|---|---|---|---|
| Consolidated Apple Dataset | Single-apple and multi-apple tray/crate images (`640 × 640`) | Bounding boxes for `class 0` (Fresh Apple) and `class 1` (Rotten Apple) | Roboflow Universe (`fruit-basket-full`, `ali-el-kateb`) + GitHub (`Healthy-Defective-Fruits`, `luischuquim`), filtered to apples only |

Before training, we verified 1-to-1 image–label correspondence, stripped non-apple object labels, verified zero missing files, and confirmed zero exact file duplicates via MD5 hashing.

Sizes after cleaning (no missing files, no exact MD5 duplicates):

| Split | Images | Share | Fresh Instances | Rotten Instances | Total Instances |
|---|---|---|---|---|---|
| Train | 581 | 70.1% | 852 | 431 | 1,283 |
| Validation | 165 | 19.9% | 288 | 157 | 445 |
| Test | 83 | 10.0% | 129 | 49 | 178 |
| **Total** | **829** | **100%** | **1,269** | **637** | **1,906** |

**Data quality findings from EDA:**
- **Class imbalance (~2:1):** Fresh instances (`66.6%`) outnumber Rotten instances (`33.4%`), so all detection metrics are reported per class as well as overall.
- **Near-duplicate scene frames:** Perceptual similarity checks found near-duplicate frames from the same physical scenes across splits (`12` of `165` validation images and `5` of `83` test images closely match a training frame). Current test scores are therefore preliminary until re-evaluated on a strictly scene-separated split.
- **Unannotated background instances:** In dense tray images from the raw source, some background apples are unannotated and are queued for label audit.

## Models

| Model | Architecture | Training Setup |
|---|---|---|
| `YOLOv8n` (Baseline) | Single-stage anchor-free CNN detector (nano variant) | Transfer learning from COCO weights; `30` epochs, batch size `4`, early stopping patience `7`, `416 × 416` input, Ultralytics default augmentations (mosaic, HSV jitter, shift, scale, flip) on Google Colab CPU |

Metrics:
- **Detection & Classification:** Precision, Recall, `mAP@50`, and `mAP@50–95` (overall and per class).
- **Counting:** Exact total count match rate (`Predicted Total == Ground Truth Total`) across test images.

## Results

83 held-out test images (`178` ground-truth apples: `129` Fresh, `49` Rotten). Full error breakdown and limitations: [Report.md](Report.md).

| Split / Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---|---|---|---|
| Validation (165 images, 445 instances) | 90.7% | 77.7% | 84.6% | 62.4% |
| **Test — Overall (83 images, 178 instances)** | **99.1%** | **98.1%** | **98.0%** | **80.8%** |
| Test — Fresh Apple (`class 0`, 129 instances) | 98.4% | 98.3% | 98.9% | — |
| Test — Rotten Apple (`class 1`, 49 instances) | 99.8% | 98.0% | 97.0% | — |

*(Note: Precision and Recall above are Ultralytics values at the F1-optimal confidence threshold of `0.59`.)*

### Counting Accuracy & Confusion Matrix (`conf = 0.25`, `IoU = 0.45`)

| Metric | Result | Breakdown |
|---|---|---|
| Exact Count Match | **92.8%** (`77 / 83` images) | `5` over-detections, `1` under-detection |
| Fresh–Rotten Confusion | **0 swaps** | `128 / 129` Fresh and `48 / 49` Rotten correctly classified |
| Background False Positives | `8` boxes | `4` predicted Fresh, `4` predicted Rotten (edge artifacts / tray reflections) |
| Missed Apples (False Negatives) | `2` apples | `1` Fresh, `1` Rotten (partial occlusion in dense trays) |

- At fixed `conf = 0.25` (`IoU = 0.45`), precision is `176 / 184 = 95.7%` and recall is `176 / 178 = 98.9%`.
- Why test scores exceed validation scores: the test set is small (`83` images, `49` rotten instances) and contains near-duplicate scene frames (`5 / 83`) shared with training. Results are preliminary until re-run on scene-disjoint splits.

Written report, with literature comparison, error analysis, and completion plan: [Report.md](Report.md).
Midterm slides: [Presentations/Mid-term-Presentation/Mid-term-Presentation.pdf](Presentations/Mid-term-Presentation/Mid-term-Presentation.pdf).

## Reproduce

Run from the repository root using Python 3.10+ and Ultralytics YOLOv8:

```bash
python -m venv .venv
source .venv/bin/activate
pip install ultralytics opencv-python pillow numpy pandas matplotlib
```

Train the `YOLOv8n` baseline (`416 × 416`, 30 epochs, batch size 4):

```bash
yolo detect train data=data/apples.yaml model=yolov8n.pt imgsz=416 epochs=30 batch=4 patience=7 project=runs/detect name=yolov8n_baseline
```

Evaluate on the test split and generate confusion matrix & prediction plots:

```bash
yolo detect val model=runs/detect/yolov8n_baseline/weights/best.pt data=data/apples.yaml split=test imgsz=416 conf=0.25 iou=0.45
```

Run inference on new images to output annotated detections, per-class counts, and rotten percentage:

```bash
yolo detect predict model=runs/detect/yolov8n_baseline/weights/best.pt source=data/test/images imgsz=416 conf=0.25 save=True save_txt=True save_conf=True
```

## Folders

| Folder | Content |
|---|---|
| `Presentations/Proposal-Presentation` | Initial project proposal deck (`PDF` & `PPTX`) |
| `Presentations/Mid-term-Presentation` | Midterm progress deck (`PDF` & `PPTX`) |
| `notebooks` | Colab notebooks for dataset cleaning, MD5 deduplication, EDA, training, and evaluation |
| `results` | Validation curves, test confusion matrix, and qualitative success/failure examples |
| `Report.md` | Full interim technical report |

## Limits

- Operates on static RGB images of apples (`Fresh` vs. `Rotten`); does not estimate intermediate ripeness grades or internal bruising invisible on the skin.
- Current evaluation splits contain near-duplicate frames from shared scenes (`5 / 83` test images) and occasional unannotated background apples in source tray images.
- Trained on CPU at `416 × 416` resolution; higher-resolution (`640 × 640`) and scene-disjoint benchmarks are scheduled for the final phase.

## References

- Fahad et al. (2022). *Fruits and Vegetables Freshness Categorization Using Deep Learning*. Computers, Materials & Continua (CMC).
- Zhang et al. (2025). *Apple varieties, diseases, and distinguishing between fresh and rotten*. PLOS ONE.
- Fischer-Brandies et al. (2025). *Fresh or Rotten? Enhancing Rotten Fruit Detection With Deep Learning & Gaussian Filtering*. IEEE Access.
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
