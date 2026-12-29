"""Perception layer: warn when an uploaded photo shows the wrong thing (no training)."""

import numpy as np

from src.clip_check import match_sentences

SENTENCES = {
    "exterior": [
        "the outside of a car",
        "a close-up of a car's painted body",
        "a car wheel",
        "a car headlight",
        "a broken car window",
        "a dented car door",
    ],
    "interior": [
        "the seats inside a car",
        "a car dashboard and steering wheel",
        "the inside trim of a car door",
    ],
    "something else": [
        "a street with people",
        "a bus or a train",
        "a room in a house",
        "an animal",
        "food on a table",
        "a person",
        "a landscape",
        "an object",
    ],
}


def looks_right(image: np.ndarray, expected: str, config: dict) -> bool:
    """True when the `expected` sentences ("exterior" or "interior") fit at least half."""
    every_sentence = [s for group in SENTENCES.values() for s in group]
    matches = dict(zip(every_sentence, match_sentences(image, every_sentence, config)))
    return sum(matches[s] for s in SENTENCES[expected]) >= 0.5
