"""Convert CarDD from COCO format to YOLO format, and zip it for Google Colab.

Run with: .venv/Scripts/python -m src.prepare_cardd

COCO keeps every box in one big JSON file, as [left, top, width, height] in pixels.
YOLO wants one text file per photo, with a line for each box:
    class center_x center_y width height
where the four numbers are fractions of the photo size, from 0 to 1.
"""

import json
import shutil
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import yaml

from src.config import ROOT

SOURCE = ROOT / "data" / "CarDD_release" / "CarDD_COCO"
TARGET = ROOT / "data" / "cardd_yolo"
SPLITS = ["train", "val", "test"]

# YOLO class numbers start at 0. The rest of the app depends on these exact names.
CLASSES = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]


def to_yolo_box(box: list[float], width: int, height: int) -> list[float] | None:
    """Turn a COCO pixel box into YOLO fractions. Return None if nothing is left of it."""
    left, top, box_width, box_height = box
    right = min(left + box_width, width)
    bottom = min(top + box_height, height)
    left, top = max(left, 0), max(top, 0)
    if right <= left or bottom <= top:
        return None
    return [
        (left + right) / 2 / width,
        (top + bottom) / 2 / height,
        (right - left) / width,
        (bottom - top) / height,
    ]


def convert_split(split: str) -> tuple[int, Counter, int]:
    """Convert one split. Return its photo count, boxes per class and skipped boxes."""
    coco = json.loads((SOURCE / f"annotations/instances_{split}2017.json").read_text(encoding="utf-8"))
    # Look classes up by name, so the order in the JSON does not matter.
    class_number = {c["id"]: CLASSES.index(c["name"]) for c in coco["categories"]}
    photos = {p["id"]: p for p in coco["images"]}

    lines = defaultdict(list)
    counts = Counter()
    skipped = 0
    for annotation in coco["annotations"]:
        photo = photos[annotation["image_id"]]
        box = to_yolo_box(annotation["bbox"], photo["width"], photo["height"])
        if box is None:
            skipped += 1
            continue
        number = class_number[annotation["category_id"]]
        counts[CLASSES[number]] += 1
        lines[photo["id"]].append(" ".join([str(number), *(f"{value:.6f}" for value in box)]))

    images, labels = TARGET / "images" / split, TARGET / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    def write(photo: dict) -> None:
        name = photo["file_name"]
        shutil.copyfile(SOURCE / f"{split}2017" / name, images / name)
        (labels / name).with_suffix(".txt").write_text("\n".join(lines[photo["id"]]))

    with ThreadPoolExecutor(8) as pool:  # copy 8 photos at a time
        list(pool.map(write, photos.values()))
    return len(photos), counts, skipped


def write_data_yaml() -> None:
    """Tell YOLO where the photos are (relative to this file) and what the classes mean."""
    data = {split: f"images/{split}" for split in SPLITS}
    data["names"] = dict(enumerate(CLASSES))
    (TARGET / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def make_zip() -> None:
    # Photos are already compressed, so we store them as they are. That is much faster.
    with zipfile.ZipFile(TARGET.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as archive:
        for file in sorted(TARGET.rglob("*")):
            if file.is_file() and file.suffix != ".cache":
                archive.write(file, file.relative_to(TARGET.parent).as_posix())


def main() -> None:
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists. Delete it first if you want to rebuild it.")
    for split in SPLITS:
        photo_count, counts, skipped = convert_split(split)
        print(f"{split}: {photo_count} photos, {counts.total()} boxes, {skipped} skipped")
        for name in CLASSES:
            print(f"    {name}: {counts[name]}")
    write_data_yaml()
    make_zip()
    print(f"Saved {TARGET} and {TARGET.with_suffix('.zip').name}")


if __name__ == "__main__":
    main()
