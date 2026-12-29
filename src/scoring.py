"""Scoring layer: turn findings into 0-100 scores. Plain Python, no AI models."""


def weighted(parts: dict[str, float], weights: dict[str, float]) -> float:
    return sum(parts[name] * weight for name, weight in weights.items())


def damage_score(area_percents: list[float], config: dict) -> float:
    """100 means no damage. Each damage costs a fixed amount plus more for its size."""
    penalty = config["damage_penalty"]
    lost = sum(penalty["per_damage"] + penalty["per_area_percent"] * a for a in area_percents)
    return max(0.0, 100 - lost)


def paint_score(clip_score: float, crack_areas: list[float], config: dict) -> float:
    """Start from the CLIP paint score and take off the usual penalty for each crack."""
    return max(0.0, clip_score - (100 - damage_score(crack_areas, config)))


def exterior_deductions(labels: list[str], config: dict) -> dict[str, float]:
    """Points to take off the exterior score. Each type of damage counts once."""
    return {name: points for name, points in config["exterior_deductions"].items() if name in labels}


def exterior_score(parts: dict[str, float], deductions: dict[str, float], config: dict) -> float:
    return max(0.0, weighted(parts, config["exterior_weights"]) - sum(deductions.values()))


def mileage_score(km: int, config: dict) -> float:
    """100 at 0 km, then halves every `half_score_km`."""
    limits = config["mileage"]
    if not 0 <= km <= limits["max_km"]:
        raise ValueError(f"Mileage must be between 0 and {limits['max_km']} km.")
    return 100 * 0.5 ** (km / limits["half_score_km"])


def wear_percent(exterior: float, interior: float, mileage: float, config: dict) -> float:
    """Higher means more worn."""
    parts = {"exterior": exterior, "interior": interior, "mileage": mileage}
    return 100 - weighted(parts, config["wear_weights"])


def resale_score(exterior: float, interior: float, wear: float, urgency: str, config: dict) -> float:
    rules = config["resale"]
    parts = {
        "exterior": exterior,
        "interior": interior,
        "low_wear": 100 - wear,
        "maintenance": rules["maintenance_points"][urgency],
    }
    return weighted(parts, rules["weights"])


def resale_band(score: float, config: dict) -> str:
    if score >= config["resale"]["ready_from"]:
        return "Ready to list"
    if score >= config["resale"]["minor_prep_from"]:
        return "Minor prep needed"
    return "Needs refurbishment"


def confidence_percent(photo_scores: list[float], detection_confidences: list[float]) -> float:
    """Average photo quality, mixed with detection confidence when there are detections."""
    photos = sum(photo_scores) / len(photo_scores)
    if not detection_confidences:
        return 100 * photos
    return 100 * (photos + sum(detection_confidences) / len(detection_confidences)) / 2
