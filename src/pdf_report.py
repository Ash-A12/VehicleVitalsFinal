"""Turn the report from report.py into a PDF that can be saved or printed."""

from io import BytesIO

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table

from src.report import score_text

STYLES = getSampleStyleSheet()
PAGE_WIDTH = A4[0] - 4 * cm  # the page without its margins
PHOTO_SIZE = (10.5 * cm, 7 * cm)  # a photo is made as large as fits in this

ESTIMATE_NOTE = (
    "<b>This is an AI estimate from photos, not an inspection.</b> It can miss damage, and it can "
    "mark damage that is not there. Have a mechanic check the car before you buy or sell it."
)
CONFIDENCE_NOTE = (
    "Confidence mixes photo quality with how sure the damage model is about its boxes. "
    "It is not the chance that this report is right."
)


def text(words: str, style: str = "BodyText") -> Paragraph:
    return Paragraph(words, STYLES[style])


def bullets(lines: list[str]) -> list[Paragraph]:
    return [Paragraph(line, STYLES["Bullet"], bulletText="\u2022") for line in lines]


def score_table(scores: dict[str, float | None]) -> Table:
    """One row with the names and one row with the scores."""
    names = [text(name.capitalize()) for name in scores]
    values = [text(f"<b>{score_text(value)}</b>") for value in scores.values()]
    table = Table([names, values], colWidths=PAGE_WIDTH / len(scores), hAlign="LEFT")
    table.setStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ])
    return table


def photo(image: np.ndarray) -> Image:
    height, width = image.shape[:2]
    shrink = min(1, 1200 / max(height, width))  # smaller photos keep the PDF small
    small = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    scale = min(PHOTO_SIZE[0] / width, PHOTO_SIZE[1] / height)
    return Image(BytesIO(data), width * scale, height * scale, hAlign="LEFT")


def photo_warnings(report: dict) -> list[str]:
    lines = [f"The {name.replace('_', ' ')} photo is {', '.join(problems)}."
             for name, problems in report["photo_problems"].items()]
    lines += [f"The {name.replace('_', ' ')} photo may show the wrong thing. The scores still include it."
              for name in report["wrong_photos"]]
    return lines


def damage_lines(report: dict, view: str) -> list[str]:
    if not report["damage_model_ready"]:
        return ["Not checked for damage yet."]
    return [f"{d['label'].capitalize()} ({d['confidence']:.0%} sure): {d['suggestion']}"
            for d in report["damage"][view]] or ["No damage marked."]


def make_pdf(report: dict, drawn: dict[str, np.ndarray]) -> bytes:
    """Return the PDF as bytes. `drawn` holds the exterior photos with damage marked."""
    resale = report["resale"]
    page = [
        text("Vehicle condition report", "Title"),
        text(ESTIMATE_NOTE),
        text(f"Mileage: {report['mileage_km']:,} km. Fuel: {report['fuel']}."),
        text("Scores", "Heading2"),
        score_table({
            "Exterior": report["exterior"]["score"],
            "Interior": report["interior"]["score"],
            "Wear (lower is better)": report["wear_percent"],
            "Resale readiness": resale["score"],
        }),
        Spacer(1, 0.2 * cm),
        text(f"Resale: <b>{resale['band'] or 'Not yet'}</b>. "
             f"Confidence: {score_text(resale['confidence_percent'])}."),
        text(CONFIDENCE_NOTE),
        text("Score details", "Heading2"),
        score_table(report["exterior"]["parts"] | report["interior"]["parts"]),
        Spacer(1, 0.2 * cm),
    ]
    page += bullets([f"{name.capitalize()}: {points} points off the exterior score"
                     for name, points in report["exterior"]["deductions"].items()])

    page.append(text(f"Servicing urgency: {report['maintenance']['urgency']}", "Heading2"))
    page += bullets(report["maintenance"]["actions"] or ["Nothing is typically due at this mileage."])

    warnings = photo_warnings(report)
    if warnings:
        page += [text("Photo warnings", "Heading2"), *bullets(warnings)]

    title = [text("Exterior photos", "Heading2")]
    for view, image in drawn.items():
        notes = bullets(damage_lines(report, view))
        # Keep each photo on the same page as its title and first few notes.
        page.append(KeepTogether([*title, text(view.capitalize(), "Heading3"), photo(image), *notes[:4]]))
        page += notes[4:]
        title = []

    file = BytesIO()
    SimpleDocTemplate(file, pagesize=A4, title="Vehicle condition report", leftMargin=2 * cm,
                      rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm).build(page)
    return file.getvalue()
