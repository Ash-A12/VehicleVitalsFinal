"""Run every step on one car and build the report."""

from dataclasses import asdict

import numpy as np

from src import exterior, interior, maintenance, photo_check, scoring
from src.preprocess import check_quality, normalise_lighting

EXTERIOR_VIEWS = ["front", "rear", "left", "right", "free"]
INTERIOR_VIEWS = ["front_seats", "rear_seats", "dashboard", "door_trims", "free"]


def score_text(value: float | None) -> str:
    """Scores that need the damage model are None until there is one."""
    return "Not yet" if value is None else f"{value:.0f}%"


def build_report(
    exterior_photos: dict[str, np.ndarray],
    interior_photos: dict[str, np.ndarray],
    km: int,
    fuel: str,
    config: dict,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Return the report and the exterior photos with damage drawn on them.

    Without a trained damage model, scores that depend on it are None rather than a guess.
    """
    mileage = scoring.mileage_score(km, config)  # also rejects impossible mileage

    quality = {f"exterior {v}": check_quality(p, config) for v, p in exterior_photos.items()}
    quality |= {f"interior {v}": check_quality(p, config) for v, p in interior_photos.items()}
    wrong_photos = [
        f"{kind} {v}"
        for kind, photos in (("exterior", exterior_photos), ("interior", interior_photos))
        for v, p in photos.items()
        if not photo_check.looks_right(p, kind, config)
    ]
    outside = {v: normalise_lighting(p) for v, p in exterior_photos.items()}
    inside = {v: normalise_lighting(p) for v, p in interior_photos.items()}

    interior_parts = interior.interior_parts(inside, config)
    interior_score = scoring.weighted(interior_parts, config["interior_weights"])
    exterior_parts = {
        "paint": exterior.paint_score(list(outside.values()), config),
        "dents": None,
        "scratches": None,
    }
    exterior_score = wear = resale = band = confidence = None
    damage = {}
    deductions = {}
    found = []

    has_detector = exterior.detector_ready(config)
    if has_detector:
        # The model was trained on photos as they are, and evening out the light made it worse.
        damage = {v: exterior.detect_damage(p, config) for v, p in exterior_photos.items()}
        found = [d for detections in damage.values() for d in detections]
        areas = {label: [d.area_percent for d in found if d.label == label]
                 for label in ("dent", "scratch", "crack")}
        exterior_parts = {
            "paint": scoring.paint_score(exterior_parts["paint"], areas["crack"], config),
            "dents": scoring.damage_score(areas["dent"], config),
            "scratches": scoring.damage_score(areas["scratch"], config),
        }
        deductions = scoring.exterior_deductions([d.label for d in found], config)
        exterior_score = scoring.exterior_score(exterior_parts, deductions, config)

    urgency, actions = maintenance.assess(km, fuel, [d.label for d in found], config)

    if has_detector:
        wear = scoring.wear_percent(exterior_score, interior_score, mileage, config)
        resale = scoring.resale_score(exterior_score, interior_score, wear, urgency, config)
        band = scoring.resale_band(resale, config)
        confidence = scoring.confidence_percent(
            [q.score for q in quality.values()], [d.confidence for d in found]
        )

    report = {
        "mileage_km": km,
        "fuel": fuel,
        "damage_model_ready": has_detector,
        "exterior": {"score": exterior_score, "parts": exterior_parts, "deductions": deductions},
        "interior": {"score": interior_score, "parts": interior_parts},
        "mileage_score": mileage,
        "wear_percent": wear,
        "maintenance": {"urgency": urgency, "actions": actions},
        "resale": {"score": resale, "band": band, "confidence_percent": confidence},
        "damage": {
            v: [asdict(d) | {"suggestion": d.suggestion} for d in detections]
            for v, detections in damage.items()
        },
        "photo_problems": {name: q.problems for name, q in quality.items() if q.problems},
        "wrong_photos": wrong_photos,
    }
    drawn = {v: exterior.draw_detections(p, damage.get(v, [])) for v, p in exterior_photos.items()}
    return report, drawn
