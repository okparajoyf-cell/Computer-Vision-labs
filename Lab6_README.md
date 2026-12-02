# Lab 6 (Capstone): Automated Parcel Inspection System (APIS)

**Course:** MIT8311 Computer Vision, MIVA Open University
**Lecturer:** Dr Yusuf Abbas Aleshinloye
**Notebook:** `MIT8311_Lab6_Capstone_Project.ipynb`

## Aim
Build a system for the Jalingo distribution hub that watches a conveyor belt and, for every parcel, detects it, checks its position, reads its destination tag and checks for damage.

## Pipeline
| Stage | Task | Model |
|---|---|---|
| 1 | Detect parcels | YOLOv8n |
| 2 | Proximity check (lane + depth) | MiDaS Small |
| 3 | Read destination tag | EasyOCR |
| 4 | Damage check | ResNet-18 |

Each parcel gets one decision: **PASS**, **CHECK** (off-lane or unreadable tag) or **REJECT** (damaged).

## What I did
1. Loaded all four models once, before the loop.
2. Generated Jalingo conveyor frames (parcels to Yola, Gombe, Damaturu and other NE cities, some damaged, some misplaced), so the true answers are known.
3. Fine-tuned YOLOv8n to detect cardboard parcels (COCO has no parcel class).
4. Ran the four-stage pipeline and drew the visual telemetry.
5. **Extensions:** a trained damage classifier (Lab 4 method), a SQLite log, a 40-frame simulated live feed with FPS, and an end-to-end evaluation against ground truth.

## Results

### Damage check: brief's method vs trained (200 test parcels)
| Method | Accuracy | Recall |
|---|---|---|
| ResNet-18 confidence (brief) | 62.0% | 59% |
| Fine-tuned ResNet-18 | 100% | 100% |

### End-to-end evaluation (57 parcels, 15 frames)
| Stage | Score |
|---|---|
| Detection precision / recall | 100% / 100% |
| Lane check | 100% |
| Destination / parcel ID OCR | 100% / 100% |
| Damage (confidence method) | 61.4% |
| Damage (trained classifier) | 100% |

### Speed (live feed, 40 frames)
212 ms per frame = **4.7 FPS**. OCR takes 166 ms (about 78%).

## Key findings
- The pre-trained YOLO could not see cardboard parcels. Fine-tuning fixed that.
- ResNet-18's confidence is a poor damage signal (62%). Training a small head gave 100%, using only 1,026 weights.
- OCR is the speed bottleneck. Reading each tag once per parcel would raise FPS a lot.

## Limitations
The frames are generated, so real CCTV footage will be harder. MiDaS depth is relative, not in metres.

## How to run
Open the notebook in Google Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all** (about 10 minutes) 

## Credits
YOLOv8: Ultralytics. MiDaS: Ranftl et al. (2022). EasyOCR: JaidedAI. ResNet-18: He et al. (2016).
