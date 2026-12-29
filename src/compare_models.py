"""Compare the first damage model with the retrained one.

Run with: .venv/Scripts/python -m src.compare_models

It answers two questions, using the confidence setting from config.yaml:
1. False alarms: on how many clean cars does each model mark damage? (Lower is better.)
2. Real damage: how well does each model still find it on the CarDD test photos?
"""

from collections import Counter

import cv2
from ultralytics import YOLO

from src.config import ROOT, load_config
from src.exterior import detect_damage

MODELS = ["models/best.pt", "models/best_v2.pt"]


def false_alarms(photos: list, config: dict) -> tuple[int, Counter]:
    """Return how many clean photos got a damage box, and on how many each class appeared."""
    marked = 0
    classes = Counter()
    for photo in photos:
        labels = {d.label for d in detect_damage(cv2.imread(str(photo)), config)}
        marked += bool(labels)
        classes.update(labels)
    return marked, classes


def test_scores(weights: str, confidence: float) -> dict[str, tuple[float, float, float]]:
    """Return mAP50, precision and recall for each class on the CarDD test photos."""
    box = YOLO(ROOT / weights).val(data=str(ROOT / "data/cardd_yolo/data.yaml"), split="test",
                                   workers=0, plots=False, verbose=False,
                                   project=str(ROOT / "runs"), name="compare", exist_ok=True)
    column = round(confidence * 999)  # the curves have 1000 points, for confidence 0 to 1
    return {
        box.names[number]: (box.box.ap50[i], box.box.p_curve[i][column], box.box.r_curve[i][column])
        for i, number in enumerate(box.box.ap_class_index)
    }


def main() -> None:
    config = load_config()
    confidence = config["detector"]["min_confidence"]
    clean_cars = sorted((ROOT / "data/clean_cars").glob("*.jpg"))
    sample_car = sorted((ROOT / "samples").glob("ext_*.jpg"))
    for weights in MODELS:
        if not (ROOT / weights).exists():
            print(f"\n{weights} is not there yet.")
            continue
        config["detector"]["weights"] = weights
        print(f"\n{weights}, confidence {confidence}")
        for name, photos in (("clean cars", clean_cars), ("sample car photos", sample_car)):
            marked, classes = false_alarms(photos, config)
            print(f"  False damage on {marked} of {len(photos)} {name}: {dict(classes)}")
        for name, (map50, precision, recall) in test_scores(weights, confidence).items():
            print(f"  {name:14} mAP50 {map50:.3f}  precision {precision:.2f}  recall {recall:.2f}")


if __name__ == "__main__":
    main()
