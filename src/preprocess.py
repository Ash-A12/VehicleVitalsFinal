"""Prepare photos: decode, check quality, even out lighting.

Only CLIP's paint and interior checks get the evened-out photos (CLAHE). YOLO gets the originals.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Quality:
    blur_variance: float
    brightness: float
    problems: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """1.0 when all three checks pass, 0.0 when all fail."""
        return 1 - len(self.problems) / 3


def decode_image(data: bytes) -> np.ndarray:
    """Turn uploaded file bytes into an image (OpenCV keeps colours in BGR order)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("This file could not be read as a photo. Use JPG or PNG.")
    return image


def check_quality(image: np.ndarray, config: dict) -> Quality:
    limits = config["image_quality"]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    short_side = min(gray.shape)

    # The blur number changes with photo size, so measure every photo at one size.
    scale = limits["min_short_side_px"] / short_side
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Sharp photos have strong edges, so the Laplacian (an edge filter) varies a lot.
    quality = Quality(
        blur_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        brightness=float(gray.mean()),
    )
    if short_side < limits["min_short_side_px"]:
        quality.problems.append("too small")
    if quality.blur_variance < limits["min_blur_variance"]:
        quality.problems.append("blurry")
    if quality.brightness < limits["min_brightness"]:
        quality.problems.append("too dark")
    return quality


def normalise_lighting(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE to lightness only, so shadows even out and colours stay the same."""
    lightness, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)
