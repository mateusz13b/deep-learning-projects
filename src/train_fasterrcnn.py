from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

from .dataset import YoloDetectionDataset, collate_fn


def build_model(num_classes: int):
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                        min_size=512, max_size=512)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on YOLO annotations.")
    parser.add_argument("--data-root", default="data/yolo")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--resume", default=None, help="Path to a Faster R-CNN checkpoint")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(args.data_root)
    loader = DataLoader(YoloDetectionDataset(root / "train"), batch_size=args.batch,
                        shuffle=True, num_workers=0, collate_fn=collate_fn)
    model = build_model(args.num_classes).to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.1)
    start_epoch = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"] if "model" in state else state)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state.get("epoch", 0))
    out_dir = Path("experiments/fasterrcnn")
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running_loss = 0.0
        for images, targets in tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in target.items() if k != "path"} for target in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()
        print(f"epoch={epoch + 1} train_loss={running_loss / max(len(loader), 1):.6f}")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch + 1}, out_dir / "last.pt")


if __name__ == "__main__":
    main()
