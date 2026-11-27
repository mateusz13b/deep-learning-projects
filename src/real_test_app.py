from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import torch
from PIL import Image, ImageDraw, ImageTk
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor


CLASS_NAMES = ["burr", "circular_cavity", "excess_material", "scratch"]
COLORS = ["#00d26a", "#00a8ff", "#ff9f1c", "#ff3b30"]


class RealTestApp:
    def __init__(self, root, image_root: Path, model_name: str, weights: Path, device: str):
        self.root = root
        self.image_root = image_root
        self.model_name = model_name
        self.weights = weights
        self.device = torch.device(device)
        self.images = sorted(p for p in image_root.glob("*/*.jpg")
                             if "_crop_preview" not in p.stem)
        if not self.images:
            raise FileNotFoundError(f"No cropped images found in {image_root}")
        self.index = 0
        self.threshold = tk.DoubleVar(value=0.25)
        self.status = tk.StringVar(value="Loading model...")
        self.canvas_image = None
        self.output_root = Path("results/real_test") / model_name
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.model = self.load_model()
        self.build_ui()
        self.show_current()

    def load_model(self):
        if self.model_name == "yolo":
            from ultralytics import YOLO
            return YOLO(str(self.weights))
        model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=512, max_size=512)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 5)
        state = torch.load(self.weights, map_location=self.device)
        model.load_state_dict(state["model"] if "model" in state else state)
        return model.to(self.device).eval()

    def build_ui(self):
        self.root.title(f"Real washer test - {self.model_name}")
        self.root.geometry("900x800")
        controls = ttk.Frame(self.root, padding=8)
        controls.pack(fill="x")
        ttk.Button(controls, text="Previous", command=self.previous).pack(side="left")
        ttk.Button(controls, text="Next", command=self.next).pack(side="left", padx=4)
        ttk.Button(controls, text="Detect current", command=self.show_current).pack(side="left", padx=4)
        ttk.Button(controls, text="Run all 25", command=self.run_all).pack(side="left", padx=4)
        ttk.Label(controls, text="Confidence:").pack(side="left", padx=(18, 4))
        ttk.Scale(controls, from_=0.05, to=0.95, variable=self.threshold,
                  orient="horizontal", length=160, command=lambda _: self.show_current()).pack(side="left")
        ttk.Label(self.root, textvariable=self.status).pack(fill="x", padx=8)
        self.image_label = ttk.Label(self.root)
        self.image_label.pack(expand=True, fill="both", padx=8, pady=8)

    def predict(self, image_path: Path):
        image = Image.open(image_path).convert("RGB")
        if self.model_name == "yolo":
            result = self.model.predict(str(image_path), imgsz=512, conf=float(self.threshold.get()), verbose=False)[0]
            return image, [(box.tolist(), int(label), float(score))
                            for box, label, score in zip(result.boxes.xyxy.cpu(), result.boxes.cls.cpu(), result.boxes.conf.cpu())]
        with torch.inference_mode():
            output = self.model([to_tensor(image).to(self.device)])[0]
        keep = output["scores"].cpu() >= float(self.threshold.get())
        return image, [(box.tolist(), int(label) - 1, float(score))
                       for box, label, score in zip(output["boxes"].cpu()[keep], output["labels"].cpu()[keep], output["scores"].cpu()[keep])]

    def draw_result(self, image_path: Path, save=True):
        image, detections = self.predict(image_path)
        draw = ImageDraw.Draw(image)
        for box, label, score in detections:
            color = COLORS[label] if 0 <= label < len(COLORS) else "red"
            name = CLASS_NAMES[label] if 0 <= label < len(CLASS_NAMES) else str(label)
            draw.rectangle(box, outline=color, width=3)
            draw.text((box[0] + 3, box[1] + 3), f"{name} {score:.2f}", fill=color)
        if save:
            destination = self.output_root / image_path.parent.name / image_path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, quality=95)
        return image, detections

    def show_current(self):
        path = self.images[self.index]
        image, detections = self.draw_result(path)
        preview = image.copy()
        preview.thumbnail((850, 680), Image.Resampling.LANCZOS)
        self.canvas_image = ImageTk.PhotoImage(preview)
        self.image_label.configure(image=self.canvas_image)
        self.status.set(f"{self.index + 1}/{len(self.images)} | expected folder: {path.parent.name} | detections: {len(detections)} | saved: {self.output_root}")

    def previous(self):
        self.index = (self.index - 1) % len(self.images)
        self.show_current()

    def next(self):
        self.index = (self.index + 1) % len(self.images)
        self.show_current()

    def run_all(self):
        rows = []
        for path in self.images:
            _, detections = self.draw_result(path)
            if detections:
                for box, label, score in detections:
                    rows.append({"image": str(path), "expected_folder": path.parent.name,
                                 "predicted_class": CLASS_NAMES[label] if 0 <= label < len(CLASS_NAMES) else label,
                                 "confidence": score, "x1": box[0], "y1": box[1],
                                 "x2": box[2], "y2": box[3]})
            else:
                rows.append({"image": str(path), "expected_folder": path.parent.name,
                             "predicted_class": "none", "confidence": 0.0,
                             "x1": "", "y1": "", "x2": "", "y2": ""})
        with (self.output_root / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "expected_folder", "predicted_class",
                                                        "confidence", "x1", "y1", "x2", "y2"])
            writer.writeheader()
            writer.writerows(rows)
        self.show_current()
        self.status.set(f"All {len(self.images)} images processed; images and predictions.csv saved to {self.output_root}")


def main():
    parser = argparse.ArgumentParser(description="GUI for testing real cropped washer photos.")
    parser.add_argument("--model", choices=["fasterrcnn", "yolo"], default="fasterrcnn")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--image-root", default="data/test_512")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --device cpu.")
    default_weights = ("experiments/fasterrcnn/last.pt" if args.model == "fasterrcnn"
                       else "runs/detect/experiments/yolo/yolo11s_noaug/weights/best.pt")
    weights = Path(args.weights or default_weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    root = tk.Tk()
    RealTestApp(root, Path(args.image_root), args.model, weights, args.device)
    root.mainloop()


if __name__ == "__main__":
    main()
