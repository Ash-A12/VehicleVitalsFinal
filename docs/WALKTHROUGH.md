# VehicleVitals walkthrough

Read this before the code. It explains what was built, how it works, and what is still wrong.

Contents:

1. [The big picture](#1-the-big-picture)
2. [What was done on the laptop](#2-what-was-done-on-the-laptop)
3. [What was done in Colab](#3-what-was-done-in-colab)
4. [File-by-file guide](#4-file-by-file-guide)
5. [A worked scoring example](#5-a-worked-scoring-example)
6. [What we changed, and what is still wrong](#6-what-we-changed-and-what-is-still-wrong)
7. [How to read the code](#7-how-to-read-the-code)

---

## 1. The big picture

You give the app 5 outside photos, 5 inside photos, the mileage and the fuel type. It gives back scores, photos with damage marked on them, servicing advice and a resale score.

The code has three layers:

1. **Perception (look).** AI models look at the photos and report what they see.
2. **Scoring (decide).** Ordinary maths turns those findings into scores. There is no AI in this layer.
3. **Presentation (show).** The report and the web page.

Keeping them apart means you can change a scoring rule without touching the AI.

A **model** is a file of learned numbers that turns an input (a photo) into an output (an answer). We use two:

- **YOLO** finds things in a photo and draws a box around each one. We trained ours to find car damage. The file is `models/best.pt`.
- **CLIP** measures how well a photo matches a sentence. It is ready-made, and we did not train it. Using a model like this, with no training of our own, is called **zero-shot**.

How a photo travels through the app:

```text
              Upload in app.py
                     |
        decode_image: file -> image
                     |
        check_quality: too small, blurry or dark?
        looks_right (CLIP): is it the right kind of photo?
                     |
        +------------+----------------------+
        |                                   |
   OUTSIDE PHOTO                       INSIDE PHOTO
        |                                   |
   original photo -> YOLO              normalise_lighting
     finds damage boxes                     |
        |                              CLIP judges seats,
   normalise_lighting -> CLIP          dashboard, cleanliness
     judges the paint                       |
        |                                   |
        +------------+----------------------+
                     |
        scoring.py and maintenance.py (+ mileage, fuel)
                     |
        build_report -> show_report in app.py
```

---

## 2. What was done on the laptop

This is the project folder that you open in VS Code.

**1. Environment.** `.venv` is a **virtual environment**: a private copy of Python with this project's libraries, so they cannot clash with other projects. It uses Python 3.13.

**2. Libraries.** They are listed in `requirements.txt`:

| Library | Why we need it |
|---|---|
| `ultralytics` | Trains and runs YOLO |
| `torch`, `torchvision` | The AI engine under YOLO and CLIP |
| `open_clip_torch` | Loads and runs CLIP |
| `opencv-python` | Opens, resizes and draws on photos |
| `streamlit` | Makes the web page from Python code |
| `pyyaml` | Reads `config.yaml` |
| `pytest` | Runs the tests |
| `matplotlib`, `ipykernel` | Charts and notebooks |
| `reportlab` | Makes the PDF report |

**3. Skeleton and base code.** The folders, `config.yaml`, the scoring rules, the photo checks, the report and the web page came first. The app could run before a damage model existed. It showed "Not yet" for the scores that needed one.

**4. Dataset.** A **dataset** is a collection of examples to learn from. We used CarDD: 4,000 photos of damaged cars, with a box around each damage. Its licence does not allow sharing the photos.

`src/prepare_cardd.py` converted the labels to the format YOLO reads and made `data/cardd_yolo.zip`. CarDD comes in three groups, called **splits**:

| Split | Photos | Boxes | Used for |
|---|---|---|---|
| train | 2,816 | 6,211 | Learning |
| val (validation) | 810 | 1,744 | Checking progress and choosing settings |
| test | 374 | 785 | The final exam |

The test photos stay out of training and out of our choices. Otherwise the final score would look better than it really is.

**5. Testing and fixing.** After Colab gave us `best.pt`, we ran the whole app, measured it, and changed what did not work. Section 6 has the details.

---

## 3. What was done in Colab

Training needs a **GPU**, a chip that does many calculations at once. Google Colab lends you one through the browser. We got a Tesla T4.

### Notebook 02, cell by cell

| Cell | What it does | Why |
|---|---|---|
| 1. Check the GPU | Stops if there is no GPU | Training without one would be far too slow |
| 2. Install Ultralytics | Installs version 8.4.254 | Colab and the laptop then use the same version |
| 3. Connect Drive | Links your Google Drive | Colab's own disk is wiped when the session ends |
| 4. Unzip the photos | Copies them to Colab's disk | Reading thousands of small files from Drive is slow |
| 5. Train | Teaches the model | The main step |
| 6. Test | Scores it on the 374 test photos | Shows how it does on photos it never saw |
| 7. Save | Copies `best.pt` to Drive | This is the file the app needs |

### How training works

We did not start from nothing. `yolov8s.pt` already recognises everyday objects, so it knows about edges, shapes and textures. Teaching it something new from there is called **transfer learning**.

1. The model takes a **batch** of 16 photos and guesses the boxes.
2. It compares its guesses with the real boxes. The size of the mistake is called the **loss**.
3. It changes its numbers slightly to make the loss smaller.
4. After 176 batches it has seen every training photo once. That is one **epoch**.
5. After each epoch it is checked on the val photos. The best version so far is kept as `best.pt`, and the newest as `last.pt`.

The settings in cell 5:

- `epochs=50`: at most 50 rounds.
- `imgsz=640`: photos are resized to 640 pixels.
- `batch=16`: 16 photos at a time.
- `patience=10`: stop early if there is no improvement for 10 epochs. This never happened, so all 50 ran.

It took 1.252 hours, about 1 hour 15 minutes.

### Reading the results

- **Precision:** of the boxes the model drew, how many were right?
- **Recall:** of the real damage, how much did it find?
- **mAP50:** one score from 0 to 1 that combines both. A box counts as correct if it overlaps the real one by at least 50%.
- **mAP50-95:** the same, but averaged over stricter and stricter overlaps.

During training, mAP50 on the val photos rose from 0.444 after epoch 1 to 0.732 after epoch 50.

Results on the test photos:

| Damage | mAP50 | mAP50-95 |
|---|---|---|
| dent | 0.629 | 0.357 |
| scratch | 0.563 | 0.323 |
| crack | 0.483 | 0.245 |
| glass shatter | 0.987 | 0.903 |
| lamp broken | 0.849 | 0.729 |
| tire flat | 0.901 | 0.890 |
| **all** | **0.735** | **0.575** |

Flat tyres have the fewest training boxes (225) but score 0.901. Scratches have the most (2,560) but score 0.563. So the number of examples is not everything. A likely reason is that scratches, dents and cracks are small and faint, while a flat tyre is large and always looks similar.

**A trap to know about:** every CarDD photo has damage. This test shows how well the model finds damage, but not how often it "finds" damage on a clean car. That turned out to be the main problem (section 6).

### What notebook 03 changes (not run in Colab yet)

`notebooks/03_retrain_clean_cars.ipynb` trains again with 432 photos of undamaged cars added:

| Split | CarDD | Clean cars | Total |
|---|---|---|---|
| train | 2,816 | 344 | 3,160 |
| val | 810 | 88 | 898 |
| test | 374 | 0 | 374 |

- Each clean photo has an **empty label file**. That tells YOLO "there is nothing to find here". YOLO calls these photos **backgrounds**.
- The training settings are the same, so a change in the results should come from the new photos.
- Results go to a new folder, `cardd_clean`, and the model is saved as `best_v2.pt`. The first model is not replaced.
- It prints the new test scores next to the old ones.

The main steps were tested on the laptop with a small set of photos. The real training has not been done.

---

## 4. File-by-file guide

### Settings

**`config.yaml`** holds the numbers the rules use: weights, penalties, limits and model names. Numbers marked "guess" are our own starting values, not measured facts.

**`src/config.py`**
- `load_config()` reads `config.yaml` and returns it as a dictionary.
- `ROOT` is the project folder, so other files can find things from there.
- Used by: `app.py`, `exterior.py`, `prepare_cardd.py`, `compare_models.py` and the tests.

### Perception

**`src/preprocess.py`** opens and checks photos.

| Function | In | Out | Called by |
|---|---|---|---|
| `decode_image` | Uploaded file | Image, or an error if it is not a photo | `app.py` |
| `check_quality` | Image | `Quality`: blur, brightness and a list of problems | `report.py` |
| `normalise_lighting` | Image | The same image with more even light | `report.py` |

`normalise_lighting` uses **CLAHE**, a method that raises contrast in small areas of a photo so that shadows hide less.

**`src/clip_check.py`** is the only file that talks to CLIP.

| Function | In | Out | Called by |
|---|---|---|---|
| `match_sentences` | Image and sentences | How well each sentence fits. The numbers add up to 1 | `exterior.py`, `photo_check.py`, `condition_score` |
| `condition_score` | Image, a good and a bad sentence | 0 to 100 | `interior.py` |

`_load` has `@lru_cache` above it. That means "remember the result", so the slow loading happens only once.

**`src/photo_check.py`** spots photos of the wrong thing.
- `looks_right(image, expected, config)` returns True or False. It compares the photo with sentences about car outsides, car insides and other things. The expected group must get at least half of the match.
- Called by: `report.py`.

**`src/exterior.py`** handles the outside of the car.

| Function | In | Out | Called by |
|---|---|---|---|
| `detector_ready` | Config | Is there a trained model file? | `report.py` |
| `detect_damage` | Image | A list of `Detection`s | `report.py`, `compare_models.py` |
| `draw_detections` | Image and detections | A copy with red boxes | `report.py` |
| `paint_score` | All outside images | 0 to 100, from CLIP | `report.py` |

A `Detection` holds the damage name, the confidence, the box, and how much of the photo the box covers. It also gives a repair suggestion.

**`src/interior.py`** handles the inside.
- `interior_parts(images, config)` returns scores for seats, dashboard and cleanliness. The sentences it uses are in `CHECKS`. Each part has one or more pairs of a good and a bad sentence, and the scores are averaged.
- Called by: `report.py`.

### Scoring

**`src/scoring.py`** is only maths. All of it is called by `report.py`.

| Function | What it works out |
|---|---|
| `weighted` | Each part times its weight, added up |
| `damage_score` | 100 minus a penalty for each damage |
| `paint_score` | The CLIP paint score minus a penalty for cracks |
| `exterior_deductions` | Points off for glass, lamps and tyres |
| `exterior_score` | The weighted parts minus the deductions, never below 0 |
| `mileage_score` | 100 at 0 km, halving every 100,000 km |
| `wear_percent` | How worn the car is. Higher is worse |
| `resale_score`, `resale_band` | The resale number and its label |
| `confidence_percent` | Photo quality mixed with YOLO's confidence |

Watch out: `exterior.py` and `scoring.py` both have a function called `paint_score`. The first asks CLIP. The second then takes off points for cracks.

**`src/maintenance.py`** gives servicing advice.
- `is_due(km, every_km, window)` checks whether the mileage is within 10% of a service interval.
- `assess(km, fuel, damage_labels, config)` returns the urgency and a list of actions. A flat tyre, a broken lamp and shattered glass each raise the urgency by one level.
- Called by: `report.py`.

### Presentation

**`src/report.py`** is the most important file. `build_report(...)` calls everything above in order. It returns the report (a dictionary) and the photos with boxes drawn on them.
- Called by: `app.py` and the tests.
- `score_text(value)` turns a score into text, such as "47%". It gives "Not yet" when there is no score.

**`src/pdf_report.py`** turns the report into a PDF.
- `make_pdf(report, drawn)` builds the pages from top to bottom and returns the file's bytes.
- Small helpers make each piece: `score_table`, `photo`, `photo_warnings` and `damage_lines`.
- Called by: `app.py` and one test.

**`app.py`** is the web page.
- `upload_group` shows the upload boxes.
- `show_score` shows one number.
- `show_report` shows the whole result.
- The code below the functions runs from top to bottom each time you click something. That is how Streamlit works. Results that must survive a click, such as the report and the PDF, are kept in `st.session_state`.

### Run on their own (the app does not use these)

**`src/prepare_cardd.py`** converts CarDD for YOLO. `convert_split` handles one split, `to_yolo_box` converts one box, `write_data_yaml` lists the damage names, and `make_zip` makes the zip.

**`src/compare_models.py`** compares `best.pt` with `best_v2.pt`. `false_alarms` counts clean cars with a false box. `test_scores` measures how well real damage is found. For now it says that `best_v2.pt` is not there yet.

### Tests

**`tests/test_rules.py`** has 30 checks. A **test** runs some code with a known input and checks the answer. They cover the scoring rules, servicing, photo quality, the wrong-photo check, paint, the interior and the full report. They use stand-ins for the AI models, so they are quick. They show that the *rules* work, not that the AI is right.

### Notebooks

- `01_explore_dataset.ipynb`: counts the photos and boxes, and draws some boxes to check the labels.
- `02_train_colab.ipynb`: the first training (done).
- `03_retrain_clean_cars.ipynb`: training with clean cars added (not run in Colab yet).

---

## 5. A worked scoring example

This is the report for the car in `samples/`. **The mileage, 50,000 km, is made up.** The fuel is petrol. Results are rounded.

**Dents.** Each damage costs 5 points, plus 3 for each 1% of the photo that it covers. YOLO marked one dent covering about 1.9%.

```text
100 - (5 + 3 x 1.9) = 89.3
```

**Scratches.** None marked, so 100.

**Paint.** CLIP gave 69.3, and there were no cracks to take off.

**Exterior.** The weights are paint 0.30, dents 0.35 and scratches 0.35.

```text
0.30 x 69.3 + 0.35 x 89.3 + 0.35 x 100 = 87.0
87.0 - 20 (glass) - 10 (lamp) - 10 (tyre) = 47.0
```

**Interior.** Seats 94.7, dashboard 88.1, cleanliness 72.2.

```text
0.40 x 94.7 + 0.30 x 88.1 + 0.30 x 72.2 = 86.0
```

**Mileage.** It halves every 100,000 km.

```text
100 x 0.5 ^ (50,000 / 100,000) = 70.7
```

**Wear.** Higher is worse.

```text
100 - (0.45 x 47.0 + 0.35 x 86.0 + 0.20 x 70.7) = 34.6
```

**Servicing.** At 50,000 km an oil change (Medium) and a tyre check (High) are due, so it starts at High. Glass, lamp and tyre damage each add a level, but it cannot go above **Critical**. Critical is worth 15 points in the resale score.

**Resale.** "Low wear" is 100 - 34.6 = 65.4.

```text
0.35 x 47.0 + 0.30 x 86.0 + 0.20 x 65.4 + 0.15 x 15 = 57.6
```

80 or more is "Ready to list" and 55 or more is "Minor prep needed". 57.6 is between them, so it is **"Minor prep needed"**.

**The maths is right, but the answer is wrong.** We saw no damage on this car. YOLO marked damage that is not there, which pulls down the exterior and resale scores. Good rules cannot fix bad findings.

---

## 6. What we changed, and what is still wrong

### What we tried and changed

**Lighting step.** At first, YOLO also got the photos with evened-out light. On the val photos mAP50 was 0.699 with that step and 0.731 without it. So YOLO now gets the original photos. The likely reason is that it was trained on original photos. CLIP still gets the evened-out ones, except in the wrong-photo check.

**Confidence threshold.** YOLO gives each box a **confidence** from 0 to 1. We drop boxes below a **threshold**. A low one finds more damage but adds false alarms. We chose 0.35 using the val photos. On the test photos that gives:

| | Precision | Recall |
|---|---|---|
| dent | 0.68 | 0.61 |
| scratch | 0.55 | 0.56 |

So the model finds about 6 in 10 dents and scratches, and nearly half of its scratch boxes are wrong.

**Wrong-photo check.** CLIP gave a high interior score to a photo of a street, so we added a warning. It wrongly flagged 1 of 300 CarDD photos, and it flagged 128 of 129 everyday photos. It also accepted all 10 sample photos. It only warns: the scores still include the photo.

**Points for glass, lamps and tyres.** At first, broken glass did not lower the exterior score directly. Now each type takes off a fixed number of points, once per car. Cracks also lower the paint score.

**Paint sentences.** The first sentences scored paint low when only the glass was broken. The new ones list broken glass, lamps and tyres as "paint is fine". Typical (median) paint scores, before and after:

| Photos | Before | After |
|---|---|---|
| Clean cars | 99 | 97 |
| Only broken glass | 4 | 100 |
| Only a broken lamp or flat tyre | 29 | 99 |
| Scratches or cracks | 18 | 4 |

**Interior sentences.** The first seat sentences gave good seats very low scores. We labelled 65 photos by eye, chose new sentences on one half of the cars, and then checked them once on the other half. Typical (median) scores on that second half:

| Part | Photos (good / bad) | Good: before, after | Bad: before, after |
|---|---|---|---|
| Seats | 16 / 4 | 13, 91 | 0, 17 |
| Dashboard | 17 / 6 | 99, 95 | 66, 40 |
| Cleanliness (not changed) | 19 / 8 | 98 | 1 |

### What is still wrong or untested

- **False damage on clean cars. This is the main problem.** The model marked damage on 17 of 23 clean cars, and on all 5 outside photos of the sample car. Reflections in windscreens, normal wheels and headlamps often fool it. The likely cause is that it never saw a clean car in training. Notebook 03 tries to fix this.
- **The retraining may not be enough.** Most of the new photos show whole cars, while many CarDD photos are close-ups. The model could wrongly learn that "whole car" means "no damage".
- **Interior scores are only tested on clear cases.** Most of the bad photos show wrecked or abandoned cars, and only 8 show bad seats. Light wear, such as a small stain or crack, is not tested. Three of the 6 bad dashboards in the second half still scored above 50.
- **Paint is only partly tested.** We have no photos of faded or peeling paint.
- **Many numbers are guesses:** the penalties, deductions, resale weights and service intervals. Nobody has compared the scores with a real inspection.
- **"Confidence" does not mean "correct".** It mixes photo quality with how sure YOLO is. The sample car's wrong report still showed 87%.
- **The service history is unknown.** The app only knows what is usually due at that mileage.

Until this improves, do not use the scores to judge or price a real car.

---

## 7. How to read the code

Read in this order:

1. `config.yaml`: the numbers.
2. `src/scoring.py`: follow it with section 5 beside you.
3. `src/maintenance.py`: short and similar.
4. `src/report.py`: how everything fits together.
5. `src/exterior.py`: YOLO.
6. `src/clip_check.py`, then `src/interior.py` and `src/photo_check.py`: CLIP.
7. `src/preprocess.py`: photo checks.
8. `app.py`: the web page, then `src/pdf_report.py`: the PDF.
9. `tests/test_rules.py`: small examples of the rules.
10. `src/prepare_cardd.py`, `src/compare_models.py` and the notebooks.

In VS Code, hold Ctrl and click a function name to jump to it.

### Things to try

Write down the old value before you change a number, and put it back afterwards.

1. Run the tests: `.venv\Scripts\python -m pytest`
2. Start the app with `.venv\Scripts\python -m streamlit run app.py`, upload the 10 photos from `samples/`, and compare the result with section 5.
3. In `config.yaml`, change `min_confidence` to 0.6 and check the same car again. Which boxes disappear?
4. Change `glass shatter` from 20 to 5. Work out the new exterior score by hand first, then check it in the app.

### Check your understanding

1. Why do we keep the test photos out of training?
2. Which layer would you change to make dents cost more? Which file?
3. The model scores 0.987 on glass, but often marks clean windscreens as shattered. How can both be true?
4. Why does YOLO get the original photo, but CLIP gets the evened-out one for paint?
5. Two photos both show broken glass. How many points come off the exterior score?

<details>
<summary>Answers</summary>

1. So that the final score shows how the model does on photos it has never seen.
2. The scoring layer. Change `damage_penalty` in `config.yaml`. The same penalty also applies to scratches and cracks.
3. The 0.987 comes from photos that all have damage. It says little about clean cars.
4. The lighting step made YOLO worse on the val photos (0.699 instead of 0.731). For CLIP we kept it, because the paint sentences worked well with it.
5. 20. Each type of damage counts once, however many photos show it.

</details>
