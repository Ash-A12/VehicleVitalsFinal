"""Scoring layer: servicing urgency from mileage and visible signs.

We know the mileage but not the service history, so this says what is typically due.
"""

LEVELS = ["Low", "Medium", "High", "Critical"]

# Detected damage that affects safety. The names must match the trained model's classes.
SAFETY_SIGNS = {
    "tire flat": "Replace or repair the flat tyre",
    "lamp broken": "Replace the broken lamp",
    "glass shatter": "Replace the shattered glass before driving",
}


def is_due(km: int, every_km: int, window: float) -> bool:
    """True when km is close to a multiple of the interval, just before or just after."""
    nearest = max(1, round(km / every_km)) * every_km
    return abs(km - nearest) <= window * every_km


def assess(km: int, fuel: str, damage_labels: list[str], config: dict) -> tuple[str, list[str]]:
    """Return the urgency level and a list of recommended actions."""
    rules = config["maintenance"]
    level = 0
    actions = []
    for service in rules["services"]:
        if fuel in service.get("skip_for", []):
            continue
        if is_due(km, service["every_km"], rules["due_window"]):
            level = max(level, LEVELS.index(service["urgency"]))
            actions.append(f"{service['name']} (typically every {service['every_km']:,} km)")

    for label, action in SAFETY_SIGNS.items():
        if label in damage_labels:
            level += 1
            actions.append(action)
    return LEVELS[min(level, len(LEVELS) - 1)], actions
