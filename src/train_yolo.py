from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11 on the Roboflow dataset.")
    parser.add_argument("--data", default="data/yolo/data.yaml")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--resume", default=None, help="Path to a YOLO last.pt checkpoint")
    parser.add_argument("--name", default="yolo11s_aug")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-aug", action="store_true")
    args = parser.parse_args()
    project = Path("experiments/yolo")
    model = YOLO(args.resume or args.model)
    train_args = dict(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                      batch=args.batch, project=str(project), name=args.name,
                      seed=42, pretrained=True, patience=25, workers=0, plots=True)
    if args.device:
        train_args["device"] = args.device
    if args.resume:
        train_args["resume"] = True
    if args.no_aug:
        train_args.update(degrees=0.0, translate=0.0, scale=0.0, shear=0.0,
                          perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=0.0,
                          mixup=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
    else:
        train_args.update(degrees=180.0, translate=0.05, scale=0.15, shear=0.0,
                          perspective=0.0, flipud=0.5, fliplr=0.5, mosaic=0.0,
                          mixup=0.0, copy_paste=0.0, hsv_h=0.01, hsv_s=0.25, hsv_v=0.25)
    model.train(**train_args)
    best = project / args.name / "weights" / "best.pt"
    print(f"Best checkpoint: {best}")
    model.val(data=args.data, imgsz=args.imgsz, split="test", plots=True,
              project=str(project), name=f"{args.name}_test")


if __name__ == "__main__":
    main()
