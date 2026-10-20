from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO


def ground_truth_classes(label_path: Path) -> set[int]:
    classes = set()
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if line.strip():
                classes.add(int(line.split()[0]))
    return classes


def main():
    parser = argparse.ArgumentParser(description="Run YOLO on five test images per defect class.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", default="data/yolo")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--output", default="results/yolo_selected")
    args = parser.parse_args()

    root = Path(args.data_root)
    image_dir, label_dir = root / "test/images", root / "test/labels"
    selected: dict[int, list[Path]] = defaultdict(list)
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        for class_id in ground_truth_classes(label_dir / f"{image_path.stem}.txt"):
            if len(selected[class_id]) < args.per_class:
                selected[class_id].append(image_path)
    images = [path for class_id in sorted(selected) for path in selected[class_id]]
    if any(len(selected[i]) < args.per_class for i in range(4)):
        raise RuntimeError(f"Not enough test images per class: {dict(selected)}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    kwargs = {"imgsz": args.imgsz, "conf": args.conf, "save": True,
              "project": str(output), "name": "predictions", "exist_ok": True}
    if args.device:
        kwargs["device"] = args.device
    results = model.predict([str(path) for path in images], **kwargs)

    rows = []
    for path, result in zip(images, results):
        gt = sorted(ground_truth_classes(label_dir / f"{path.stem}.txt"))
        if result.boxes is None or len(result.boxes) == 0:
            rows.append({"image": str(path), "ground_truth": gt, "predicted_class": "",
                         "confidence": 0.0, "x1": "", "y1": "", "x2": "", "y2": ""})
            continue
        best = int(result.boxes.conf.argmax().item())
        box = result.boxes.xyxy[best].tolist()
        rows.append({"image": str(path), "ground_truth": gt,
                     "predicted_class": int(result.boxes.cls[best].item()),
                     "confidence": float(result.boxes.conf[best].item()),
                     "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Selected images: {len(images)}")
    print(f"CSV: {output / 'predictions.csv'}")


if __name__ == "__main__":
    main()
