from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET

import pandas as pd
from PIL import Image

from .config import LABELS, SPLITS, TEST, TRAIN, VAL, ProjectConfig

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASKEDFACE_DIRS = ("CMFD", "IMFD")
IMFD_SUFFIXES = {
    "Mask_Chin": "mask_chin",
    "Mask_Mouth_Chin": "mask_mouth_chin",
    "Mask_Nose_Mouth": "mask_nose_mouth",
}


@dataclass(frozen=True, slots=True)
class ImageRecord:
    path: Path
    label: str
    label_id: int
    source_id: str


def source_id_from_path(path: Path) -> str:
    """Return the FFHQ identifier shared by related generated images."""
    match = re.match(r"(\d+)", path.stem)
    if match:
        return match.group(1).zfill(5)
    return path.stem


def _maskedface_label(path: Path, root_name: str) -> str:
    if root_name == "CMFD":
        return "correct"
    for suffix, label in IMFD_SUFFIXES.items():
        if path.stem.endswith(f"_{suffix}"):
            return label
    raise ValueError(f"Cannot determine IMFD label from filename: {path.name}")


def discover_maskedface_images(raw_root: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    for raw_dir_name in MASKEDFACE_DIRS:
        label_root = raw_root / raw_dir_name
        if not label_root.exists():
            raise FileNotFoundError(f"Missing dataset directory: {label_root}")
        label = _maskedface_label(Path("sample.jpg"), raw_dir_name) if raw_dir_name == "CMFD" else None
        for path in sorted(label_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            resolved_label = label or _maskedface_label(path, raw_dir_name)
            records.append(
                ImageRecord(
                    path=path,
                    label=resolved_label,
                    label_id=label_to_id[resolved_label],
                    source_id=source_id_from_path(path),
                )
            )
    if not records:
        raise FileNotFoundError(f"No MaskedFace-Net image files found under {raw_root}")
    return records


def _find_medical_mask_root(raw_root: Path) -> Path | None:
    for candidate in sorted(raw_root.glob("Medical mask*")):
        if not candidate.is_dir():
            continue
        image_dirs = list(candidate.rglob("images"))
        annotation_dirs = list(candidate.rglob("annotations"))
        if image_dirs and annotation_dirs:
            return candidate
    return None


def extract_no_mask_crops(raw_root: Path, output_dir: Path, max_images: int = 5000) -> list[ImageRecord]:
    dataset_root = _find_medical_mask_root(raw_root)
    if dataset_root is None:
        return []
    image_dir = next(dataset_root.rglob("images"))
    annotation_dir = next(dataset_root.rglob("annotations"))
    image_lookup = {path.name.lower(): path for path in image_dir.iterdir() if path.is_file()}
    output_dir.mkdir(parents=True, exist_ok=True)
    label_id = {label: index for index, label in enumerate(LABELS)}["no_mask"]
    records: list[ImageRecord] = []
    seen_boxes: set[tuple[str, tuple[int, int, int, int]]] = set()
    for annotation_path in sorted(annotation_dir.glob("*.json")):
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        image_name = str(payload.get("FileName", ""))
        image_path = image_lookup.get(image_name.lower())
        if image_path is None:
            continue
        no_mask_index = 0
        for annotation in payload.get("Annotations", []):
            if annotation.get("classname") != "face_no_mask":
                continue
            box = annotation.get("BoundingBox", [])
            if len(box) != 4:
                continue
            try:
                left, top, right, bottom = map(int, box)
                image_key = str(image_path.resolve()).lower()
                box_key = (image_key, (left, top, right, bottom))
                if box_key in seen_boxes:
                    continue
                seen_boxes.add(box_key)
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    width, height = image.size
                    box_width = max(right - left, 1)
                    box_height = max(bottom - top, 1)
                    margin_x = int(box_width * 0.15)
                    margin_y = int(box_height * 0.15)
                    crop_box = (
                        max(0, left - margin_x),
                        max(0, top - margin_y),
                        min(width, right + margin_x),
                        min(height, bottom + margin_y),
                    )
                    crop = image.crop(crop_box)
                    if crop.width < 24 or crop.height < 24:
                        continue
                    safe_image_name = re.sub(r"[^A-Za-z0-9_-]", "_", image_path.name)
                    source_id = f"medical_{safe_image_name}"
                    crop_name = f"{source_id}_{no_mask_index}.jpg"
                    crop_path = output_dir / crop_name
                    crop.save(crop_path, quality=95)
                    records.append(
                        ImageRecord(
                            path=crop_path,
                            label="no_mask",
                            label_id=label_id,
                            source_id=source_id,
                        )
                    )
                    no_mask_index += 1
                    if len(records) >= max_images:
                        return records
            except (OSError, ValueError, TypeError):
                continue
    return records


def extract_fmld_mafa_crops(raw_root: Path, output_dir: Path, max_images: int = 50000) -> list[ImageRecord]:
    """Extract only MAFA faces from FMLD XML annotations; WIDER is intentionally ignored."""
    fmld_root = raw_root / "FMLD"
    annotation_root = fmld_root / "FMLD_annotations"
    mafa_root = fmld_root / "MAFA"
    if not annotation_root.exists() or not mafa_root.exists():
        return []

    image_lookup = {path.name.lower(): path for path in mafa_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
    output_dir.mkdir(parents=True, exist_ok=True)
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    name_to_label = {"masked_face": "correct", "unmasked_face": "no_mask"}
    records: list[ImageRecord] = []
    seen_boxes: set[tuple[str, tuple[int, int, int, int]]] = set()

    for xml_path in sorted(annotation_root.rglob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
            database = root.findtext("source/database", default="")
            if database != "MAFA":
                continue
            image_name = root.findtext("filename", default="")
            image_path = image_lookup.get(Path(image_name).name.lower())
            if image_path is None:
                continue
            source_id = f"fmld_mafa_{xml_path.parent.name}_{image_path.stem}"
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image_width, image_height = image.size
                for object_index, object_node in enumerate(root.findall("object")):
                    label = name_to_label.get(object_node.findtext("name", default=""))
                    difficult = object_node.findtext("difficult", default="0")
                    if label is None or difficult == "1":
                        continue
                    box_node = object_node.find("bndbox")
                    if box_node is None:
                        continue
                    left = int(float(box_node.findtext("xmin", default="0")))
                    top = int(float(box_node.findtext("ymin", default="0")))
                    right = int(float(box_node.findtext("xmax", default="0")))
                    bottom = int(float(box_node.findtext("ymax", default="0")))
                    box_key = (str(image_path.resolve()).lower(), (left, top, right, bottom))
                    if box_key in seen_boxes:
                        continue
                    seen_boxes.add(box_key)
                    box_width = max(right - left, 1)
                    box_height = max(bottom - top, 1)
                    margin_x = int(box_width * 0.15)
                    margin_y = int(box_height * 0.15)
                    crop = image.crop(
                        (
                            max(0, left - margin_x),
                            max(0, top - margin_y),
                            min(image_width, right + margin_x),
                            min(image_height, bottom + margin_y),
                        )
                    )
                    if crop.width < 24 or crop.height < 24:
                        continue
                    crop_name = f"{source_id}_{object_index}.jpg"
                    crop_path = output_dir / crop_name
                    crop.save(crop_path, quality=95)
                    records.append(ImageRecord(crop_path, label, label_to_id[label], source_id))
                    if len(records) >= max_images:
                        return records
        except (ET.ParseError, OSError, ValueError, TypeError):
            continue
    return records


def discover_images(raw_root: Path, processed_root: Path) -> list[ImageRecord]:
    records = discover_maskedface_images(raw_root)
    no_mask_records = extract_no_mask_crops(raw_root, processed_root / "no_mask_crops")
    fmld_records = extract_fmld_mafa_crops(raw_root, processed_root / "fmld_mafa_crops")
    records.extend(no_mask_records)
    records.extend(fmld_records)
    return records


def _grouped_split(records: list[ImageRecord], config: ProjectConfig) -> dict[str, list[ImageRecord]]:
    config.split.validate()
    groups: dict[str, list[ImageRecord]] = {}
    for record in records:
        groups.setdefault(record.source_id, []).append(record)

    source_ids = sorted(groups)
    random.Random(config.split.seed).shuffle(source_ids)
    n = len(source_ids)
    train_end = int(n * config.split.train_ratio)
    val_end = train_end + int(n * config.split.val_ratio)
    assignments = {
        source_id: TRAIN if index < train_end else VAL if index < val_end else TEST
        for index, source_id in enumerate(source_ids)
    }
    output = {split: [] for split in SPLITS}
    for record in records:
        output[assignments[record.source_id]].append(record)
    for split in SPLITS:
        output[split].sort(key=lambda item: (item.label_id, item.source_id, str(item.path)))
    return output


def _frame(records: list[ImageRecord], split: str, raw_root: Path) -> pd.DataFrame:
    def relative_or_absolute(path: Path) -> str:
        try:
            return str(path.relative_to(raw_root))
        except ValueError:
            return str(path)

    return pd.DataFrame(
        [
            {
                "path": relative_or_absolute(record.path),
                "absolute_path": str(record.path.resolve()),
                "label": record.label,
                "label_id": record.label_id,
                "source_id": record.source_id,
                "split": split,
            }
            for record in records
        ]
    )


def prepare_data(raw_root: Path, output_dir: Path, config: ProjectConfig) -> dict[str, object]:
    records = discover_images(raw_root, output_dir)
    split_records = _grouped_split(records, config)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[pd.DataFrame] = []
    summary: dict[str, object] = {
        "labels": list(LABELS),
        "label_to_id": {label: index for index, label in enumerate(LABELS)},
        "seed": config.split.seed,
        "ratios": {
            "train": config.split.train_ratio,
            "val": config.split.val_ratio,
            "test": config.split.test_ratio,
        },
        "total_images": len(records),
        "total_source_ids": len({record.source_id for record in records}),
        "splits": {},
    }
    for split in SPLITS:
        frame = _frame(split_records[split], split, raw_root)
        frame.to_csv(output_dir / f"{split}.csv", index=False)
        all_rows.append(frame)
        counts = frame["label"].value_counts().to_dict()
        summary["splits"][split] = {
            "images": len(frame),
            "source_ids": int(frame["source_id"].nunique()),
            "class_counts": {label: int(counts.get(label, 0)) for label in LABELS},
        }

    pd.concat(all_rows, ignore_index=True).to_csv(output_dir / "manifest.csv", index=False)
    (output_dir / "label_map.json").write_text(
        json.dumps({label: index for index, label in enumerate(LABELS)}, indent=2),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

