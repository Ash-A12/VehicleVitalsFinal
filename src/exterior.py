"""Perception layer: find damage on the outside of the car.

Returns findings only. Scores for dents and scratches are worked out in scoring.py.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from src.clip_check import match_sentences
from src.config import ROOT

SUGGESTIONS = {
    "dent": "Paintless dent repair may be enough",
    "scratch": "Try polishing; deep scratches need repainting",
    "crack": "Repair or replace the cracked part",
    "glass shatter": "Replace the glass before driving",
    "lamp broken": "Replace the lamp",
    "tire flat": "Repair or replace the tyre before driving",
}

# Broken glass, lamps and tyres are not paint problems, so they count as "paint is fine".
PAINT_FINE = ["a shiny car", "a broken car window", "a broken headlight", "a flat tyre"]
PAINT_BAD = ["scratched car paint", "peeling car paint", "faded car paint"]


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # left, top, right, bottom in pixels
    area_percent: float  # share of the photo that the box covers

    @property
    def suggestion(self) -> str:
        return SUGGESTIONS.get(self.label, "Have this inspected")


def detector_ready(config: dict) -> bool:
    return (ROOT / config["detector"]["weights"]).exists()


@lru_cache(maxsize=1)
def _load(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


def detect_damage(image: np.ndarray, config: dict) -> list[Detection]:
    model = _load(str(ROOT / config["detector"]["weights"]))
    result = model.predict(image, conf=config["detector"]["min_confidence"], verbose=False)[0]
    height, width = image.shape[:2]
    detections = []
    for box in result.boxes:
        left, top, right, bottom = box.xyxy[0].tolist()
        detections.append(
            Detection(
                label=result.names[int(box.cls)].lower(),
                confidence=float(box.conf),
                box=(round(left), round(top), round(right), round(bottom)),
                area_percent=100 * (right - left) * (bottom - top) / (width * height),
            )
        )
    return detections


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    drawn = image.copy()
    size = max(1, round(min(image.shape[:2]) / 400))
    for d in detections:
        left, top, right, bottom = d.box
        cv2.rectangle(drawn, (left, top), (right, bottom), (0, 0, 255), 2 * size)
        cv2.putText(drawn, f"{d.label} {d.confidence:.0%}", (left, max(top - 6, 20 * size)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * size, (0, 0, 255), 2 * size)
    return drawn


def paint_score(images: list[np.ndarray], config: dict) -> float:
    """Return 0-100: how well the photos fit "nothing wrong with the paint"."""
    sentences = PAINT_FINE + PAINT_BAD
    scores = [100 * sum(match_sentences(image, sentences, config)[:len(PAINT_FINE)])
              for image in images]
    return sum(scores) / len(scores)
