# RotSpot-GenAI: project report

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Rony Levy, Noa Cohen, Lian Maor.
State of the project at the interim (December 2026). Setup, commands and figures are in [README.md](README.md).

## Summary

One image containing one or multiple apples goes in; per-apple bounding boxes (`Fresh` vs. `Rotten`), class counts, and batch rotten-apple percentage come out. Because downstream sorting and spoilage estimation depend directly on reliable localization and classification, `YOLOv8n` object detection is the model we train and measure.

The question: **how accurately can a single-stage `YOLOv8n` detector trained at `416 × 416` on consolidated public apple datasets localize, classify, and count fresh vs. rotten apples across single-fruit and multi-apple tray scenes?**

On 83 test images (`178` ground-truth apples), fine-tuned `YOLOv8n` achieves **98.0% mAP@50** (`98.9%` Fresh, `97.0%` Rotten), **80.8% mAP@50–95**, and **92.8% exact total count match** (`77 / 83` images) with **zero Fresh–Rotten class swaps**. However, EDA uncovered near-duplicate scene frames across splits (`5 / 83` test images) and unannotated background apples in source tray images, making current numbers preliminary until re-evaluated on a strictly scene-separated split.

## Need

Manual visual inspection of apples for rot in agricultural sorting, storage, and retail quality control is slow, labor-intensive, and inconsistent—particularly when early decay spots resemble natural skin blemishes or when apples overlap in trays. Existing image-level classifiers determine whether a single cropped fruit is rotten, but cannot localize or count individual apples in multi-fruit batches. An automated detection-and-counting pipeline provides objective, reproducible batch spoilage estimates (`Rotten %`) from a single image.

## Previous work

| Work | What it does | Reported result | Limit, and relation to us |
|---|---|---|---|
| Fahad et al., Fruits and Vegetables Freshness Categorization Using Deep Learning, CMC 2022 | Multi-class freshness detection across 11 fruits and vegetables using YOLOv5 and VGG-16 (~60,000 images) | mAP@0.5: `0.968` (fresh apples), `0.929` (rotten apples) | Broad multi-produce scope across many freshness grades; we focus specifically on apple localization, binary classification, and batch counting |
| Zhang et al., Apple varieties, diseases, and distinguishing between fresh and rotten, PLOS ONE 2025 | Whole-image classification of apple varieties, diseases, and fresh vs. rotten using InceptionV3 + improved OAO (2,320 images) | Accuracy: `98.28%` | Image-level classification only; cannot localize or count multiple apples in one frame |
| Fischer-Brandies et al., Fresh or Rotten? Enhancing Rotten Fruit Detection With DL & Gaussian Filtering, IEEE Access 2025 | Whole-image rotten fruit classification across 8 fruit types with Gaussian filtering + ResNet50 transfer learning (3,200 images) | Accuracy: `99.70%` | Whole-image classification without bounding boxes or instance counting; motivates our transfer-learning baseline |
| Jocher et al., Ultralytics YOLOv8, 2023 | Single-stage anchor-free object detection architecture | Standard COCO detection benchmark | Our core detection and classification architecture (`YOLOv8n`) |

## What changed since the proposal

| Proposal | Now | Reason |
|---|---|---|
| Retail shelf photos | Consolidated single-apple and multi-apple tray datasets (`640 × 640`) | Public shelf datasets lacked reliable bounding-box annotations for apple spoilage |
| Three classes (`Fresh`, `Rotten`, `Unknown`) | Two classes (`Fresh Apple`, `Rotten Apple`) | Establish a clean binary baseline on verified labels before introducing ambiguous categories |
| Synthetic training data generation | Real annotated public apple images (`829` images, `1,906` instances) | Prove core detection and counting performance on real visual decay patterns first |

Added after team review: beyond standard detection metrics (`mAP@50`, `mAP@50–95`), every evaluation run computes image-level **exact apple count match** and batch **rotten-apple percentage**, directly aligning evaluation with the end-user quality-control task.

## Data

| Set | Train / validation / test | Labels |
|---|---|---|
| Consolidated Apple Dataset (Roboflow `fruit-basket-full` + GitHub `Healthy-Defective-Fruits`, apples only) | `581` / `165` / `83` images (`829` total, `640 × 640`) | `1,906` bounding boxes (`1,269` Fresh Apple, `637` Rotten Apple) |

- All images are standardized to `640 × 640` pixels and converted to unified 2-class YOLO annotation format (`class 0`: Fresh Apple, `class 1`: Rotten Apple).
- Data cleaning verified strict 1-to-1 correspondence between image and label files, removed non-apple object annotations, and confirmed zero missing files and zero exact byte-level duplicates via MD5 hashing.
- **Class imbalance:** Fresh apples (`1,269`, `66.6%`) outnumber Rotten apples (`637`, `33.4%`) at roughly a `2:1` ratio across all splits (`852/431` train, `288/157` val, `129/49` test). All detection metrics are therefore tracked per class.
- **Near-duplicate leak risk:** Perceptual similarity analysis revealed near-duplicate frames taken from the same physical scenes across splits (`12 / 165` validation images and `5 / 83` test images match a training frame). Removing scene overlap is prioritized in our completion plan.
- **Partial ground-truth coverage:** In dense multi-apple tray images from the upstream source, several background apples lack ground-truth boxes; these images are flagged for manual label verification.

## Method

**Pipeline:** Input RGB image (`640 × 640`) → resize to `416 × 416` → single-stage `YOLOv8n` forward pass → confidence filtering and Non-Maximum Suppression (`IoU = 0.45`) → per-class instance counting (`Fresh`, `Rotten`, `Total`) → batch spoilage percentage computation:

$$\text{Rotten Apple \%} = \left(\frac{\text{Rotten Apples}}{\text{Total Apples}}\right) \times 100$$

**Model & Training Setup:** We fine-tuned `YOLOv8n` (nano) initialized from COCO pretrained weights (`yolov8n.pt`) for `30` epochs on Google Colab CPU with batch size `4`, early stopping patience `7`, input resolution `416 × 416`, and Ultralytics default data augmentations (mosaic, HSV color jitter, random shift, scale, and horizontal flip). The best checkpoint (`best.pt`) is selected based on validation performance.

**Metrics:**
1. **Localization & Classification:** Precision, Recall, `mAP@50`, and `mAP@50–95` (overall and per class).
2. **Counting Accuracy:** Exact total count match rate across the `83` test images at confidence threshold `0.25` and `IoU = 0.45`.

## Results

### Detection and classification (`83` test images, `178` ground-truth apples)

| Split / Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---|---|---|---|
| Validation set (`165` images, `445` instances) | 90.7% | 77.7% | 84.6% | 62.4% |
| **Test set — Overall (`83` images, `178` instances)** | **99.1%** | **98.1%** | **98.0%** | **80.8%** |
| Test set — Fresh Apple (`129` instances) | 98.4% | 98.3% | 98.9% | — |
| Test set — Rotten Apple (`49` instances) | 99.8% | 98.0% | 97.0% | — |

*(Precision and Recall above are Ultralytics values evaluated at the F1-optimal confidence threshold of `0.59`.)*

### Counting and confusion matrix (`conf = 0.25`, `IoU = 0.45`)

| Ground Truth \ Predicted | Predicted Fresh | Predicted Rotten | Predicted Background (FN) |
|---|---|---|---|
| **Actual Fresh (`129`)** | **128** | **0** | **1** |
| **Actual Rotten (`49`)** | **0** | **48** | **1** |
| **Actual Background (FP)** | **4** | **4** | — |

- **Exact image count match:** `77 / 83` test images (**92.8%**), with `5` over-detected images and `1` under-detected image.
- **Operating-point metrics (`conf = 0.25`):** Precision `176 / 184 = 95.7%`, Recall `176 / 178 = 98.9%`.
- **Validation vs. Test gap:** Test metrics (`98.0% mAP@50`) exceed validation metrics (`84.6% mAP@50`) because the test split is small (`83` images, `49` rotten apples) and includes `5` near-duplicate scene frames matching training scenes. Thus, current test results serve as an optimistic preliminary baseline.

## Error analysis

| Cause | How often (test set, `conf = 0.25`) | Effect on output | Planned fix |
|---|---|---|---|
| Background false positives | `8` detections (`4` Fresh, `4` Rotten) across `5` images | Over-counts apples and skews Rotten % | Tune confidence (`0.35–0.50`) and NMS thresholds; suppress low-confidence edge boxes (`~0.32`) |
| Partial occlusion in dense trays | `2` missed apples (`1` Fresh, `1` Rotten) | Under-counts total apples | Train at native `640 × 640` resolution and add occluded multi-apple examples |
| Fresh–Rotten class confusion | `0` swaps observed on test set | None on current test split | Validate on borderline early-rot apples and diverse cultivars |
| Unannotated background apples | Observed in dense tray source images | Penalizes precision on valid detections | Audit and complete missing bounding-box labels before retraining |

## Limits

- **Preliminary split independence:** `5 / 83` test images and `12 / 165` validation images are near-duplicate frames of training scenes; true generalization requires scene-disjoint splitting.
- **Single-model baseline:** Only `YOLOv8n` at `416 × 416` has been evaluated so far; resolution (`416` vs. `640`) and model-scale ablations remain to be run.
- **Visual scope:** Limited to visible surface decay on apples; early internal spoilage and varied lighting/packaging conditions are underrepresented.

## Plan to the final (proposed owners and dates)

| Task | Technical scope | Owner | Due | Risk | Fallback |
|---|---|---|---|---|---|
| 1. Extend the data | Add apple images with varied lighting, angles, partial occlusion, and decay types | Rony | 20 Dec 2026 | Few usable rotten-apple images | Keep current dataset and apply targeted augmentations |
| 2. Review labels & re-split | Audit unannotated apples, group frames by physical scene, and re-split into scene-disjoint Train / Val / Test | Rony | 23 Dec 2026 | Subjective fresh/rotten boundary | Second reviewer adjudicates borderline cases |
| 3. Improve & compare models | Retrain `YOLOv8n` on scene-disjoint splits (`416 × 416` vs. `640 × 640`) and compare against baseline | Lian | 31 Dec 2026 | Slow CPU training at `640 × 640` | Keep `YOLOv8n` at `416 × 416` and tune epochs/augmentations |
| 4. Test on unseen images | Evaluate generalization on held-out external images, per-class metrics, and error categories | Lian | 5 Jan 2027 | Performance drop on unseen sources | Report honestly and expand training diversity |
| 5. Final system & repo | Package counting + Rotten % inference script, demo, final slides, and clean GitHub repo | Noa | 10 Jan 2027 | Over/under-counting on overlaps | Tune confidence and NMS thresholds on validation set |

## Reproducing

[README.md](README.md#reproduce) contains the exact environment setup, training, validation, and inference commands.

## References

- Fahad et al. (2022). *Fruits and Vegetables Freshness Categorization Using Deep Learning*. Computers, Materials & Continua (CMC).
- Zhang et al. (2025). *Apple varieties, diseases, and distinguishing between fresh and rotten*. PLOS ONE.
- Fischer-Brandies et al. (2025). *Fresh or Rotten? Enhancing Rotten Fruit Detection With Deep Learning & Gaussian Filtering*. IEEE Access.
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. https://github.com/ultralytics/ultralytics
