from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

try:
    from .dataset import YoloDetectionDataset, collate_fn
except ImportError:  # direct execution: python src/train_fasterrcnn.py
    from dataset import YoloDetectionDataset, collate_fn


def build_model(num_classes: int):
    model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                        min_size=512, max_size=512)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


def validate_map50(model, loader, device):
    """Evaluate mAP@0.5 on validation data without touching the test split."""
    metric = MeanAveragePrecision(box_format="xyxy")
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            outputs = model([image.to(device) for image in images])
            predictions = [{key: value.detach().cpu() for key, value in output.items()}
                           for output in outputs]
            references = [{key: value.cpu() for key, value in target.items()
                           if key in {"boxes", "labels"}} for target in targets]
            metric.update(predictions, references)
    return float(metric.compute()["map_50"])


def validate_loss(model, loader, device):
    """Compute validation loss for training curves without optimizer updates."""
    model.train()
    total_loss = 0.0
    with torch.no_grad():
        for images, targets in loader:
            images = [image.to(device) for image in images]
            clean_targets = [{key: value.to(device) for key, value in target.items() if key != "path"}
                             for target in targets]
            losses = model(images, clean_targets)
            total_loss += float(sum(losses.values()).item())
    return total_loss / max(len(loader), 1)


def main():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on YOLO annotations.")
    parser.add_argument("--data-root", default="data/yolo")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--resume", default=None, help="Path to a Faster R-CNN checkpoint")
    parser.add_argument("--no-aug", action="store_true", help="Disable training augmentation")
    parser.add_argument("--patience", type=int, default=25,
                        help="Epochs without validation mAP50 improvement before stopping")
    parser.add_argument("--min-delta", type=float, default=1e-4,
                        help="Minimum validation mAP50 improvement counted as progress")
    parser.add_argument("--log-file", default="results/fasterrcnn_training.csv",
                        help="CSV file for train loss and validation mAP50 history")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(args.data_root)
    loader = DataLoader(YoloDetectionDataset(root / "train", augment=not args.no_aug), batch_size=args.batch,
                        shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(YoloDetectionDataset(root / "valid", augment=False), batch_size=args.batch,
                            shuffle=False, num_workers=0, collate_fn=collate_fn)
    model = build_model(args.num_classes).to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.1)
    start_epoch = 0
    best_val_map50 = float("-inf")
    stale_epochs = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"] if "model" in state else state)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state.get("epoch", 0))
        best_val_map50 = float(state.get("best_val_map50", best_val_map50))
        stale_epochs = int(state.get("stale_epochs", 0))
    out_dir = Path("experiments/fasterrcnn")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if start_epoch == 0 or not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["epoch", "train_loss", "val_loss", "val_map50", "learning_rate",
                                         "best_val_map50", "stale_epochs"])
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
        val_loss = validate_loss(model, val_loader, device)
        val_map50 = validate_map50(model, val_loader, device)
        improved = val_map50 > best_val_map50 + args.min_delta
        if improved:
            best_val_map50 = val_map50
            stale_epochs = 0
        else:
            stale_epochs += 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
                 "best_val_map50": best_val_map50, "stale_epochs": stale_epochs}
        torch.save(state, out_dir / "last.pt")
        if improved:
            torch.save(state, out_dir / "best.pt")
        with log_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([epoch + 1, running_loss / max(len(loader), 1),
                                         val_loss, val_map50, optimizer.param_groups[0]["lr"],
                                         best_val_map50, stale_epochs])
        print(f"epoch={epoch + 1} train_loss={running_loss / max(len(loader), 1):.6f} "
              f"val_mAP50={val_map50:.6f} best={best_val_map50:.6f} "
              f"patience={stale_epochs}/{args.patience}")
        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}; best val_mAP50={best_val_map50:.6f}")
            break


if __name__ == "__main__":
    main()
