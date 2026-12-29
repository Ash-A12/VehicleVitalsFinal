# VehicleVitals — AI Vehicle Condition & Maintenance Scorer

**Goal:** Upload 5 exterior photos, 5 interior photos and the mileage. Get back condition scores, damage highlights, a servicing urgency level and a resale readiness score.
**Timeline:** 10 days (POC → usable demo → dealer feedback)
**Stack:** Python, YOLOv8 (Ultralytics), CLIP / vision-LLM, OpenCV, FastAPI (optional), Streamlit UI

---

## 1. The core problem (read this first)

You can't measure a "% score" directly from a photo. The model can only **detect things** (a dent here, a stain there) or **classify things** (this seat looks worn). Scores are **formulas we design** on top of those detections.

So the system has 3 layers:

1. **Perception**: models find damage and judge condition (AI part)
2. **Scoring**: rules turn detections into 0–100 scores (logic part, fully ours)
3. **Presentation**: annotated images, a report and recommendations (UI part)

This split is the main design idea. It lets us swap models later without breaking the scores.

---

## 2. Inputs

| Input | Spec | Validation |
|---|---|---|
| Exterior images | Exactly 5: front, rear, left, right, one free angle (any lighting) | JPG/PNG, ≥ 640px short side, blur check |
| Interior images | Exactly 5: front seats, rear seats, dashboard, door trims, one free shot | Same as above |
| Mileage | Integer, in km | 0 – 500,000 |
| (Optional) Vehicle age, fuel type | Year, petrol/diesel/EV | Makes the maintenance estimate better |

**Image quality gate (MVP):** reject or warn on blurry images (Laplacian variance) and very dark images (mean brightness). Varied lighting is a stated input condition, so we normalise with CLAHE before inference.

---

## 3. Outputs and how each one is computed

### 3.1 Exterior condition score (0–100)
| Sub-score | Source | MVP method |
|---|---|---|
| Paint % | Fading, peeling, mismatched panels | CLIP zero-shot (scratched, peeling or faded paint vs a shiny car or damage that is not paint) − the same penalty for each YOLO `crack` detection |
| Dents % | YOLO detections, class `dent` | 100 − penalty(count × relative area) |
| Scratches % | YOLO detections, class `scratch` | Same penalty formula |

`Exterior = 0.3·Paint + 0.35·Dents + 0.35·Scratches − deductions` (weights go in a config file and get tuned later)

Deductions cover damage that is not a paint, dent or scratch problem: glass shatter 20, lamp broken 10, tire flat 10. Each type counts once per car, and the score never goes below 0. The report lists them, so you can see why a score dropped.

### 3.2 Interior condition score (0–100)
| Sub-score | MVP method |
|---|---|
| Seats % | CLIP zero-shot: clean seats vs torn seats |
| Dashboard % | CLIP zero-shot: good vs cracked, dusty or broken (average of four sentence pairs) |
| Cleanliness % | CLIP zero-shot: tidy vs dirty or cluttered, across all interior shots |

`Interior = 0.4·Seats + 0.3·Dashboard + 0.3·Cleanliness`

> **Hard part:** there are almost no public datasets for interior condition. That's why the MVP uses **zero-shot** models (no training). If a dealer gives us real photos later, we label them and fine-tune.

### 3.3 Overall wear & tear % (0–100, higher = more wear)
`Wear = 100 − (0.45·Exterior + 0.35·Interior + 0.20·MileageScore)`
`MileageScore` falls off smoothly with km, e.g. 100 at 0 km and about 50 at 100,000 km.

### 3.4 Maintenance health indicator
Rule-based for the MVP (no image AI needed):
- Mileage bands → expected service milestones (oil change, brake pads, timing belt, tyres)
- Visible signals push urgency up (flat tyre, broken lamp, shattered glass), one level for each type
- Output: **Low / Medium / High / Critical** plus a list of recommended actions

### 3.5 Visual damage highlights
- Bounding boxes (stretch goal: segmentation masks) drawn on each exterior image
- Label + confidence + a one-line suggestion per damage, e.g. "Dent, rear-left door: PDR (paintless dent repair) likely"

### 3.6 Resale readiness score (0–100) + confidence
- Mix of Exterior, Interior, Wear and Maintenance urgency
- **Confidence** comes from image quality and average detection confidence. Blurry or partial photos mean lower confidence.
- Output band: *Ready to list / Minor prep needed / Needs refurbishment*

---

## 4. Feature list, prioritised

### Must-have (MVP, Days 1–7)
- [ ] F1 Upload 5 + 5 images + mileage (Streamlit)
- [ ] F2 Image quality check (blur, brightness) + lighting normalisation
- [ ] F3 Exterior damage detection (YOLOv8 trained on a public car-damage dataset)
- [ ] F4 Exterior sub-scores: paint, dents, scratches
- [x] F5 Interior sub-scores via zero-shot: seats, dashboard, cleanliness
- [ ] F6 Scoring engine (weights in `config.yaml`)
- [ ] F7 Maintenance urgency (rules)
- [ ] F8 Annotated damage images
- [ ] F9 Resale readiness + confidence
- [x] F10 Report page + downloadable PDF/JSON

### Should-have (Days 8–9)
- [ ] F11 Repair cost estimate range (₹) per damage type
- [ ] F12 Comparison view: before/after or two vehicles
- [ ] F13 Simple history store (SQLite) of scanned vehicles

### Nice-to-have (post 10 days)
- [ ] Segmentation masks instead of boxes
- [ ] Fine-tuned interior model trained on dealer data
- [ ] Mobile capture guide (overlay showing which angle to shoot)
- [ ] REST API for dealer software

### Out of scope
- Mechanical/engine diagnosis from photos (not possible; we only estimate from mileage)
- Exact market price prediction

---

## 5. Architecture

```
Streamlit UI
   │  images + mileage
   ▼
Preprocess (quality gate, CLAHE, resize)
   ├──► Exterior: YOLOv8 damage detector ──► detections
   │              CLIP paint check
   └──► Interior: CLIP / vision-LLM ──► condition labels
   ▼
Scoring engine (pure Python, config-driven)
   ▼
Report: scores · annotated images · urgency · resale band
```

### Folder structure
```
VehicleVitals/
├── REQUIREMENTS.md
├── README.md
├── requirements.txt
├── config.yaml            # score weights, thresholds
├── data/                  # datasets (gitignored)
├── models/                # trained weights (gitignored)
├── samples/               # 10 test images of a real car
├── src/
│   ├── preprocess.py
│   ├── exterior.py
│   ├── interior.py
│   ├── scoring.py
│   ├── maintenance.py
│   ├── report.py
│   └── pdf_report.py
├── app.py                 # Streamlit
└── notebooks/
    └── 01_explore_dataset.ipynb
```

---

## 6. 10-day plan

| Day | Focus | Deliverable |
|---|---|---|
| 1 | Requirements, setup, dataset, first inference | Repo + env + dataset downloaded + YOLO runs on a sample image |
| 2 | Train YOLOv8 on car damage (Google Colab GPU) | `best.pt`, mAP numbers |
| 3 | Preprocessing + exterior pipeline + annotation drawing | `exterior.py` returns detections + annotated images |
| 4 | Interior zero-shot (CLIP) + prompt tuning | `interior.py` returns seat/dash/cleanliness scores |
| 5 | Scoring engine + maintenance rules | `scoring.py`, `maintenance.py` + unit tests |
| 6 | Streamlit app end to end | Working demo on your laptop |
| 7 | Report export + testing on real cars (hostel/friends/parking lot) | Calibrated weights, PDF report |
| 8 | Polish + repair cost estimate | Demo-ready |
| 9 | Talk to 2–3 dealers (used-car lots near Dadri/Greater Noida) | Feedback notes |
| 10 | Fix top feedback items, README, GitHub, demo video | Public repo + portfolio entry |

---

## 7. Day 1, in detail

**Concepts to learn today (about 1 hr):**
1. Object detection vs classification vs segmentation: what each one outputs
2. What YOLO does: one pass over the image → boxes + class + confidence
3. Zero-shot classification with CLIP: compare an image to text prompts, no training needed
4. Why we keep scoring as rules separate from the models

**Tasks:**
1. Create `Desktop/VehicleVitals` and the folder structure above
2. Python venv + install: `ultralytics opencv-python streamlit torch torchvision open_clip_torch pyyaml`
3. Get a car-damage dataset (CarDD, or a Roboflow Universe "car damage" set in YOLO format). Check the class names and count images per class.
4. Run a pretrained YOLOv8n on one car photo just to see the output format (boxes, classes, confidence)
5. Shoot your own 10 sample photos (5 ext + 5 int) of any car. These become the test set.
6. `git init` + first commit + push to GitHub

**End-of-day check:** you can explain the 3-layer design in 2 lines, YOLO runs, and the dataset is on disk.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Interior has no training data | Zero-shot first; collect dealer photos later |
| Scores feel arbitrary | Keep weights in config; calibrate on real cars on Day 7; show *why* (detections) next to each score |
| Lighting/reflections cause false scratches | CLAHE + confidence threshold + quality gate |
| No GPU on laptop | Train on Google Colab (free T4) |
| Dealer adoption | Pitch the exterior report first (easiest value); bring a printed sample report |
