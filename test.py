from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.config import load_config
from src.data import build_dataloaders, build_transforms, load_splits
from src.explain import GradCAM, denormalize_tensor, find_gradcam_layer, save_gradcam_overlay
from src.metrics import compute_metrics, save_confusion_matrix
from src.models import get_model
from src.utils import get_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on test split.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradcam", action="store_true")
    parser.add_argument("--gradcam-samples", type=int, default=6)
    return parser.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []

    for images, labels in tqdm(loader):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(probs.argmax(dim=1).cpu().tolist())
        y_prob.extend(probs.cpu().tolist())

    return y_true, y_pred, y_prob


def save_gradcam_examples(
    model,
    model_name: str,
    config: dict,
    predictions: pd.DataFrame,
    run_dir: Path,
    device: torch.device,
    sample_count: int,
) -> None:
    target_layer = find_gradcam_layer(model, model_name)
    if target_layer is None:
        print(f"Grad-CAM is not configured for {model_name}; skipping visual explanations.")
        return

    frame, _ = load_splits(config["paths"]["splits_csv"])
    test_frame = frame[frame["split"] == "test"].reset_index(drop=True).copy()
    merged = pd.concat([test_frame, predictions], axis=1)
    correct = merged[merged["y_true"] == merged["y_pred"]].head(sample_count // 2)
    wrong = merged[merged["y_true"] != merged["y_pred"]].head(sample_count - len(correct))
    examples = pd.concat([correct, wrong], ignore_index=True)
    if examples.empty:
        print("No test examples available for Grad-CAM.")
        return

    transform = build_transforms(config["data"]["image_size"], is_training=False)
    cam_runner = GradCAM(model, target_layer)
    model.eval()

    for idx, row in examples.iterrows():
        image = Image.open(row["image_path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        cam, _ = cam_runner(tensor, class_idx=int(row["y_pred"]))
        clean_image = denormalize_tensor(tensor)
        status = "correct" if row["y_true"] == row["y_pred"] else "wrong"
        output_path = (
            run_dir
            / "gradcam"
            / f"{idx:03d}_{status}_{row['true_label']}_as_{row['pred_label']}.png"
        )
        save_gradcam_overlay(clean_image, cam, output_path)

    cam_runner.close()
    print(f"Saved Grad-CAM examples to {run_dir / 'gradcam'}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config["data"]["split_seed"])
    device = get_device()
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    class_names = [idx_to_class[idx] for idx in range(len(idx_to_class))]

    batch_size = args.batch_size or config["training"]["batch_size"]
    loaders, _ = build_dataloaders(
        splits_csv=config["paths"]["splits_csv"],
        image_size=config["data"]["image_size"],
        batch_size=batch_size,
        num_workers=config["data"]["num_workers"],
        augment=False,
    )

    model = get_model(
        model_name=model_name,
        num_classes=len(class_to_idx),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred, y_prob = predict(model, loaders["test"], device)
    metrics = compute_metrics(y_true, y_pred, class_names)

    run_dir = checkpoint_path.parent
    save_confusion_matrix(y_true, y_pred, class_names, run_dir / "confusion_matrix.png")
    save_json(metrics, run_dir / "test_metrics.json")

    predictions = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "true_label": [class_names[idx] for idx in y_true],
            "pred_label": [class_names[idx] for idx in y_pred],
            "confidence": [max(row) for row in y_prob],
        }
    )
    predictions.to_csv(run_dir / "test_predictions.csv", index=False)

    if args.gradcam:
        save_gradcam_examples(
            model=model,
            model_name=model_name,
            config=config,
            predictions=predictions,
            run_dir=run_dir,
            device=device,
            sample_count=args.gradcam_samples,
        )

    print(f"Model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    for key, value in metrics.items():
        if key != "classification_report":
            print(f"{key}: {value:.4f}")
    print(f"Saved test artifacts to {run_dir}")


if __name__ == "__main__":
    main()
