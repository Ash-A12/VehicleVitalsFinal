"""Streamlit web page. Run with: .venv/Scripts/python -m streamlit run app.py"""

import json

import streamlit as st

from src.config import load_config
from src.pdf_report import make_pdf
from src.preprocess import decode_image
from src.report import EXTERIOR_VIEWS, INTERIOR_VIEWS, build_report, score_text


def upload_group(title: str, views: list[str], key: str) -> dict:
    st.subheader(title)
    files = {}
    for column, view in zip(st.columns(len(views)), views):
        label = view.replace("_", " ").capitalize()
        files[view] = column.file_uploader(label, type=["jpg", "jpeg", "png"], key=f"{key}_{view}")
    return files


def show_score(column, label: str, value: float | None) -> None:
    column.metric(label, score_text(value))


def show_report(report: dict, drawn: dict, pdf: bytes) -> None:
    if not report["damage_model_ready"]:
        st.warning("There is no trained damage model yet, so dents, scratches, "
                   "wear and resale are not scored.")
    for photo, problems in report["photo_problems"].items():
        st.warning(f"The {photo.replace('_', ' ')} photo is {', '.join(problems)}. Consider retaking it.")

    for photo in report["wrong_photos"]:
        kind = photo.split()[0]
        expected = "the outside of a car" if kind == "exterior" else "the inside of a car"
        st.error(f"The {photo.replace('_', ' ')} photo does not look like {expected}. "
                 "Check it, because the scores below still include it.")

    columns = st.columns(4)
    show_score(columns[0], "Exterior", report["exterior"]["score"])
    show_score(columns[1], "Interior", report["interior"]["score"])
    show_score(columns[2], "Wear (lower is better)", report["wear_percent"])
    show_score(columns[3], "Resale readiness", report["resale"]["score"])
    if report["resale"]["band"]:
        st.success(f"{report['resale']['band']} "
                   f"(confidence {report['resale']['confidence_percent']:.0f}%)")

    st.subheader("Score details")
    parts = report["exterior"]["parts"] | report["interior"]["parts"]
    for column, (name, value) in zip(st.columns(len(parts)), parts.items()):
        show_score(column, name.capitalize(), value)
    for name, points in report["exterior"]["deductions"].items():
        st.write(f"- {name.capitalize()}: {points} points off the exterior score")

    st.subheader(f"Servicing urgency: {report['maintenance']['urgency']}")
    for action in report["maintenance"]["actions"] or ["Nothing is typically due at this mileage."]:
        st.write(f"- {action}")

    st.subheader("Exterior photos")
    for column, (view, image) in zip(st.columns(len(drawn)), drawn.items()):
        column.image(image, channels="BGR", caption=view.capitalize())
        for d in report["damage"].get(view, []):
            column.caption(f"{d['label'].capitalize()}: {d['suggestion']}")

    left, right = st.columns(2)
    left.download_button("Download report (PDF)", pdf, "vehicle_report.pdf", "application/pdf")
    right.download_button("Download report (JSON)", json.dumps(report, indent=2),
                          "vehicle_report.json", "application/json")


st.set_page_config(page_title="VehicleVitals", layout="wide")
st.title("VehicleVitals")
config = load_config()

exterior_files = upload_group("Exterior photos", EXTERIOR_VIEWS, "ext")
interior_files = upload_group("Interior photos", INTERIOR_VIEWS, "int")
km = st.number_input("Mileage (km)", 0, config["mileage"]["max_km"], 50000, step=1000)
fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "EV"])

missing = sum(f is None for f in [*exterior_files.values(), *interior_files.values()])
if missing:
    st.caption(f"{missing} photos left to add.")
if st.button("Check this car", type="primary", disabled=missing > 0):
    try:
        with st.spinner("Checking the photos. The first run also downloads a model."):
            outside = {v: decode_image(f.getvalue()) for v, f in exterior_files.items()}
            inside = {v: decode_image(f.getvalue()) for v, f in interior_files.items()}
            report, drawn = build_report(outside, inside, km, fuel, config)
            # Streamlit reruns this file on every click, so make the PDF once and keep it.
            st.session_state["result"] = report, drawn, make_pdf(report, drawn)
    except ValueError as error:
        st.session_state.pop("result", None)
        st.error(str(error))
if "result" in st.session_state:
    show_report(*st.session_state["result"])
