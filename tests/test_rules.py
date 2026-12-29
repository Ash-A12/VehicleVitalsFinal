"""Tests for the parts that need no AI model. Run with: .venv/Scripts/python -m pytest"""

import json

import cv2
import numpy as np
import pytest

from src import exterior, interior, maintenance, pdf_report, photo_check, report, scoring
from src.config import load_config
from src.preprocess import check_quality, decode_image, normalise_lighting

config = load_config()


@pytest.mark.parametrize("weights", [
    config["exterior_weights"], config["interior_weights"],
    config["wear_weights"], config["resale"]["weights"],
])
def test_weights_add_up_to_one(weights):
    assert sum(weights.values()) == pytest.approx(1)


def test_mileage_score():
    assert scoring.mileage_score(0, config) == 100
    assert scoring.mileage_score(100_000, config) == 50
    with pytest.raises(ValueError):
        scoring.mileage_score(-1, config)


def test_damage_score():
    assert scoring.damage_score([], config) == 100
    assert scoring.damage_score([2.0], config) == 89  # 5 for the damage + 3 x 2%
    assert scoring.damage_score([50.0] * 5, config) == 0  # never below zero


def test_cracks_lower_paint():
    assert scoring.paint_score(90, [], config) == 90
    assert scoring.paint_score(90, [2.0], config) == 79  # 5 for the crack + 3 x 2%
    assert scoring.paint_score(5, [50.0], config) == 0  # never below zero


def test_exterior_deductions():
    perfect = {"paint": 100, "dents": 100, "scratches": 100}
    points = config["exterior_deductions"]
    assert scoring.exterior_deductions(["dent", "scratch"], config) == {}
    glass = scoring.exterior_deductions(["glass shatter", "glass shatter", "dent"], config)
    assert glass == {"glass shatter": points["glass shatter"]}  # counted once
    assert scoring.exterior_score(perfect, glass, config) == pytest.approx(100 - points["glass shatter"])
    everything = scoring.exterior_deductions(list(points), config)
    ruined = {"paint": 0, "dents": 0, "scratches": 10}
    assert scoring.exterior_score(ruined, everything, config) == 0  # never below zero


def test_wear_and_resale():
    assert scoring.wear_percent(100, 100, 100, config) == pytest.approx(0)
    assert scoring.resale_score(100, 100, 0, "Low", config) == pytest.approx(100)
    assert scoring.resale_band(85, config) == "Ready to list"
    assert scoring.resale_band(60, config) == "Minor prep needed"
    assert scoring.resale_band(20, config) == "Needs refurbishment"


def test_confidence():
    assert scoring.confidence_percent([1, 1], []) == 100
    assert scoring.confidence_percent([1, 1], [0.5]) == 75


@pytest.mark.parametrize("km, fuel, damage, expected", [
    (500, "Petrol", [], "Low"),
    (10_500, "Petrol", [], "Medium"),
    (10_500, "EV", [], "Low"),
    (40_000, "Petrol", [], "High"),
    (100_000, "Petrol", [], "Critical"),
    (500, "Petrol", ["tire flat"], "Medium"),
    (500, "Petrol", ["glass shatter"], "Medium"),
    (100_000, "Petrol", ["tire flat"], "Critical"),
])
def test_maintenance_urgency(km, fuel, damage, expected):
    assert maintenance.assess(km, fuel, damage, config)[0] == expected


def test_photo_quality():
    noise = np.random.default_rng(0).integers(0, 255, (700, 900, 3), np.uint8)
    assert check_quality(noise, config).problems == []
    assert check_quality(np.zeros((100, 100, 3), np.uint8), config).problems == [
        "too small", "blurry", "too dark"]
    assert normalise_lighting(noise).shape == noise.shape


def test_decode_image():
    data = cv2.imencode(".png", np.zeros((10, 20, 3), np.uint8))[1].tobytes()
    assert decode_image(data).shape == (10, 20, 3)
    for bad in (b"", b"not a photo"):
        with pytest.raises(ValueError):
            decode_image(bad)


@pytest.mark.parametrize("best_sentence, exterior_ok, interior_ok", [
    ("a dented car door", True, False),
    ("the seats inside a car", False, True),
    ("a bus or a train", False, False),
])
def test_photo_check(monkeypatch, best_sentence, exterior_ok, interior_ok):
    """Pretend CLIP is sure about one sentence, so the test needs no model."""
    monkeypatch.setattr(photo_check, "match_sentences",
                        lambda image, sentences, config: [float(s == best_sentence) for s in sentences])
    assert photo_check.looks_right(None, "exterior", config) == exterior_ok
    assert photo_check.looks_right(None, "interior", config) == interior_ok


def test_report(monkeypatch):
    """Stand-ins for the models: a dent on every photo, one broken glass and one wrong photo."""
    photos = {v: np.full((700, 900, 3), i, np.uint8) for i, v in enumerate(report.EXTERIOR_VIEWS)}
    inside = {v: np.full((700, 900, 3), 200, np.uint8) for v in report.INTERIOR_VIEWS}
    seen = []

    def detect(image, config):
        seen.append(image)
        dent = exterior.Detection("dent", 0.8, (100, 100, 200, 200), 1.0)
        glass = exterior.Detection("glass shatter", 0.9, (300, 300, 400, 400), 1.0)
        return [dent, glass] if image is photos["left"] else [dent]

    monkeypatch.setattr(exterior, "detector_ready", lambda config: True)
    monkeypatch.setattr(exterior, "detect_damage", detect)
    monkeypatch.setattr(exterior, "paint_score", lambda images, config: 90)
    monkeypatch.setattr(interior, "interior_parts",
                        lambda images, config: {"seats": 80, "dashboard": 80, "cleanliness": 80})
    monkeypatch.setattr(photo_check, "looks_right",
                        lambda image, kind, config: image is not photos["rear"])

    result, drawn = report.build_report(photos, inside, 50_000, "Petrol", config)

    assert all(a is b for a, b in zip(seen, photos.values()))  # the detector gets unchanged photos
    assert result["wrong_photos"] == ["exterior rear"]
    assert result["exterior"]["parts"] == {"paint": 90, "dents": 60, "scratches": 100}
    assert result["exterior"]["deductions"] == {"glass shatter": 20}
    assert result["exterior"]["score"] == pytest.approx(83 - 20)
    assert result["resale"]["band"] is not None
    assert set(drawn) == set(photos)
    json.dumps(result)  # the app lets people download the report as JSON


@pytest.mark.parametrize("best_sentence, expected", [
    ("a shiny car", 100),
    ("a broken car window", 100),  # broken glass is not a paint problem
    ("peeling car paint", 0),
])
def test_paint_sentences(monkeypatch, best_sentence, expected):
    monkeypatch.setattr(exterior, "match_sentences",
                        lambda image, sentences, config: [float(s == best_sentence) for s in sentences])
    assert exterior.paint_score([None, None], config) == expected


def test_interior_parts(monkeypatch):
    """Scores are averaged over the photos of a part and its sentence pairs."""
    photos = {view: view for view in report.INTERIOR_VIEWS}
    monkeypatch.setattr(interior, "condition_score",
                        lambda image, good, bad, config: 80 if image == "front_seats" else 40)
    parts = interior.interior_parts(photos, config)
    assert parts == {"seats": 60, "dashboard": 40, "cleanliness": 48}


@pytest.mark.parametrize("detector_ready", [True, False])
def test_pdf(monkeypatch, detector_ready):
    """The PDF can be made with damage, and before there is a damage model."""
    photos = {v: np.full((700, 900, 3), 200, np.uint8) for v in report.EXTERIOR_VIEWS}
    inside = {v: np.full((700, 900, 3), 200, np.uint8) for v in report.INTERIOR_VIEWS}
    dent = exterior.Detection("dent", 0.8, (100, 100, 200, 200), 1.0)
    monkeypatch.setattr(exterior, "detector_ready", lambda config: detector_ready)
    monkeypatch.setattr(exterior, "detect_damage", lambda image, config: [dent] * 40)
    monkeypatch.setattr(exterior, "paint_score", lambda images, config: 90)
    monkeypatch.setattr(interior, "interior_parts",
                        lambda images, config: {"seats": 80, "dashboard": 80, "cleanliness": 80})
    monkeypatch.setattr(photo_check, "looks_right", lambda image, kind, config: False)

    result, drawn = report.build_report(photos, inside, 50_000, "Petrol", config)
    lines = pdf_report.damage_lines(result, "front")

    assert pdf_report.make_pdf(result, drawn).startswith(b"%PDF")
    assert len(lines) == (40 if detector_ready else 1)
    assert report.score_text(result["exterior"]["score"]) == ("62%" if detector_ready else "Not yet")
