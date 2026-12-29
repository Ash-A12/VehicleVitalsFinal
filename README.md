# VehicleVitals

Upload 5 exterior photos, 5 interior photos and the mileage of a car. Get back condition scores, highlighted damage, servicing urgency and a resale readiness score.

Status: the whole flow works with our trained damage model (`models/best.pt`, YOLOv8s trained on CarDD).

- **Damage:** on 374 test photos the model scores 0.74 mAP50. It is strong on shattered glass, broken lamps and flat tyres, and only fair on dents, scratches and cracks. At our confidence setting it finds about 6 in 10 dents and scratches, so treat those scores as a guide.
- **Exterior score:** cracks lower the paint part. Shattered glass, a broken lamp or a flat tyre takes points off the whole score, and the report shows how many. The points are our guesses, in `config.yaml`.
- **False alarms (main problem):** the model marked damage on 17 of 23 clean cars, because every photo it trained on had damage. Do not trust the exterior, wear or resale scores until it is retrained with clean cars.
- **Paint:** the CLIP sentences now ignore broken glass, lamps and tyres. Faded and peeling paint is not tested.
- **Interior:** CLIP scores, tested on 65 labelled photos of 60 cars (`data/interior_check`). They separate clearly good interiors from clearly bad ones. Light wear is not tested, and only 8 photos had bad seats.
- **Wrong photos:** the app warns when a photo does not look like the outside or inside of a car. The scores still include that photo.

See `REQUIREMENTS.md` for the full plan.

## Next step: retrain with clean cars

1. Upload `data/clean_extra.zip` (432 photos of undamaged cars) to the `VehicleVitals` folder in Google Drive.
2. Run `notebooks/03_retrain_clean_cars.ipynb` in Colab.
3. Put `best_v2.pt` in `models/`, next to `best.pt`.
4. Compare both models with `.venv\Scripts\python -m src.compare_models`. Switch to the new one only if it has fewer false alarms and still finds real damage.

## How it works

1. **Perception** (`src/exterior.py`, `src/interior.py`, `src/photo_check.py`, `src/clip_check.py`): models find damage, judge condition and spot wrong photos. `src/preprocess.py` checks the photos first and evens out the light for CLIP. The damage model gets the original photos, because that scored better.
2. **Scoring** (`src/scoring.py`, `src/maintenance.py`): our own rules turn those findings into scores, using the numbers in `config.yaml`.
3. **Presentation** (`src/report.py`, `src/pdf_report.py`, `app.py`): the report, annotated images, the PDF and the web page.

## Setup (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m streamlit run app.py
```

## Sample photos

`samples/` holds 10 free-to-use photos of one car (see `samples/SOURCES.md`). To use your own, replace them and keep the names:

- Exterior: `ext_front.jpg`, `ext_rear.jpg`, `ext_left.jpg`, `ext_right.jpg`, `ext_free.jpg`
- Interior: `int_front_seats.jpg`, `int_rear_seats.jpg`, `int_dashboard.jpg`, `int_door_trims.jpg`, `int_free.jpg`
