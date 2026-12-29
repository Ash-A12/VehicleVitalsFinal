"""Perception layer: judge seats, dashboard and cleanliness with CLIP (no training)."""

import numpy as np

from src.clip_check import condition_score

# part: (photos to look at, pairs of a good and a bad sentence). Scores are averaged over the pairs.
# Chosen on one half of data/interior_check and confirmed on the other half.
CHECKS = {
    "seats": (
        ["front_seats", "rear_seats"],
        [("clean car seats", "torn car seats")],
    ),
    "dashboard": (
        ["dashboard"],
        [
            ("a car dashboard in good condition", "a cracked, faded, scratched car dashboard"),
            ("a clean car dashboard", "a dusty, broken car dashboard"),
            ("an intact car dashboard", "a smashed car dashboard with missing parts"),
            ("a well kept dashboard", "a damaged dashboard with a crack"),
        ],
    ),
    "cleanliness": (
        ["front_seats", "rear_seats", "dashboard", "door_trims", "free"],
        [("a clean, tidy car interior", "a dirty, dusty, cluttered car interior")],
    ),
}


def interior_parts(images: dict[str, np.ndarray], config: dict) -> dict[str, float]:
    """Return a 0-100 score for each part, averaged over its photos and sentence pairs."""
    parts = {}
    for part, (views, pairs) in CHECKS.items():
        scores = [
            condition_score(images[view], good, bad, config) for view in views for good, bad in pairs
        ]
        parts[part] = sum(scores) / len(scores)
    return parts
