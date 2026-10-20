from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .dataset import YoloDetectionDataset, collate_fn


def main():
    parser = argparse.ArgumentParser(description="Evaluate Faster R-CNN with COCO-style mAP.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/yolo")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=512, max_size=512)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 5)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device).eval()
    loader = DataLoader(YoloDetectionDataset(Path(args.data_root) / "test"), batch_size=2,
                        shuffle=False, num_workers=0, collate_fn=collate_fn)
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    with torch.inference_mode():
        for images, targets in loader:
            outputs = model([image.to(device) for image in images])
            predictions = [{k: v.cpu() for k, v in output.items()} for output in outputs]
            references = [{k: v.cpu() for k, v in target.items() if k in {"boxes", "labels"}} for target in targets]
            metric.update(predictions, references)
    values = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in metric.compute().items()}
    Path("results").mkdir(exist_ok=True)
    Path("results/fasterrcnn_metrics.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
