from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import load_config
from src.data import build_dataloaders
from src.metrics import save_history_plot
from src.models import get_model
from src.utils import ensure_dir, get_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one model with validation.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Train only classifier/head layers first.",
    )
    parser.add_argument(
        "--unfreeze-at-epoch",
        type=int,
        default=None,
        help="Unfreeze all layers at this epoch. Use with --freeze-backbone for gradual unfreezing.",
    )
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def run_one_epoch(model, loader, criterion, optimizer, device, scaler=None, train=True):
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            use_amp = scaler is not None and device.type == "cuda"
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def freeze_backbone_for_head_training(model: nn.Module) -> None:
    trainable_markers = ("classifier", "fc", "head", "cbam")
    for name, parameter in model.named_parameters():
        parameter.requires_grad = any(marker in name for marker in trainable_markers)


def unfreeze_all_layers(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(args.seed)

    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    training_cfg = config["training"]
    data_cfg = config["data"]
    paths = config["paths"]

    epochs = args.epochs or training_cfg["epochs"]
    batch_size = args.batch_size or training_cfg["batch_size"]
    learning_rate = args.lr or training_cfg["learning_rate"]
    augment = config["augmentation"]["enabled"] and not args.no_augment

    loaders, class_to_idx = build_dataloaders(
        splits_csv=paths["splits_csv"],
        image_size=data_cfg["image_size"],
        batch_size=batch_size,
        num_workers=data_cfg["num_workers"],
        augment=augment,
    )

    model = get_model(
        model_name=args.model_name,
        num_classes=len(class_to_idx),
        pretrained=args.pretrained,
    ).to(device)

    if args.freeze_backbone:
        freeze_backbone_for_head_training(model)
        print(f"Frozen backbone. Trainable parameters: {count_trainable_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=training_cfg["label_smoothing"])
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=training_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=training_cfg["amp"] and device.type == "cuda")

    run_dir = ensure_dir(
        Path(paths["output_dir"]) / "runs" / args.model_name / f"seed_{args.seed}"
    )
    best_val_acc = -1.0
    best_epoch = 0
    wait = 0
    history = []
    started = time.time()

    for epoch in range(1, epochs + 1):
        if args.unfreeze_at_epoch is not None and epoch == args.unfreeze_at_epoch:
            unfreeze_all_layers(model)
            optimizer = AdamW(
                model.parameters(),
                lr=learning_rate * 0.1,
                weight_decay=training_cfg["weight_decay"],
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs - epoch + 1, 1))
            print(f"Unfroze all layers at epoch {epoch}. Fine-tuning lr={learning_rate * 0.1}")

        print(f"\nEpoch {epoch}/{epochs} | {args.model_name} | seed={args.seed}")
        train_loss, train_acc = run_one_epoch(
            model, loaders["train"], criterion, optimizer, device, scaler=scaler, train=True
        )
        val_loss, val_acc = run_one_epoch(
            model, loaders["val"], criterion, optimizer, device, scaler=None, train=False
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)
        print(row)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_name": args.model_name,
                    "seed": args.seed,
                    "num_classes": len(class_to_idx),
                    "class_to_idx": class_to_idx,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "best_val_acc": best_val_acc,
                    "best_epoch": best_epoch,
                },
                run_dir / "best.pt",
            )
        else:
            wait += 1
            if wait >= training_cfg["patience"]:
                print(f"Early stopping after {training_cfg['patience']} stale epochs.")
                break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    save_history_plot(history, run_dir / "learning_curves.png")
    save_json(
        {
            "model_name": args.model_name,
            "seed": args.seed,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "duration_seconds": round(time.time() - started, 2),
            "run_dir": str(run_dir),
        },
        run_dir / "train_summary.json",
    )
    print(f"\nBest val_acc={best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Saved artifacts to {run_dir}")


if __name__ == "__main__":
    main()
