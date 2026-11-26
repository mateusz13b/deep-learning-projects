"""Create Grad-CAM examples for one trained mask classifier.

The script samples a subset of the test split and saves one correctly and one
incorrectly classified example for every class (10 images in total).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from matplotlib import cm, pyplot as plt
from torchvision import transforms

from _bootstrap import add_src_to_path

add_src_to_path()

from masknet.config import ImageConfig
from masknet.dataset import load_frame
from masknet.models import build_model


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def get_target_layer(model_name: str, model: torch.nn.Module) -> torch.nn.Module:
    if model_name == "cnn":
        return model.network.layer4[-1]
    if model_name == "hybrid":
        return model.cnn[-1]
    if model_name == "vit":
        # The patch embedding still has a 14x14 spatial layout, which makes
        # it suitable for a Grad-CAM map before tokens enter the Transformer.
        return model.patch_embed
    raise ValueError(f"Unsupported model: {model_name}")


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _inputs, output) -> None:
        self.activations = output

    def _save_gradients(self, _module, _grad_inputs, grad_outputs) -> None:
        self.gradients = grad_outputs[0]

    def __call__(self, image: torch.Tensor, class_id: int) -> tuple[int, float, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        probabilities = torch.softmax(logits, dim=1)
        predicted = int(logits.argmax(dim=1).item())
        confidence = float(probabilities[0, predicted].item())
        logits[0, class_id].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")
        activations = self.activations.detach()
        gradients = self.gradients.detach()
        weights = gradients.mean(dim=tuple(range(2, gradients.ndim)), keepdim=True)
        cam = (weights * activations).sum(dim=1).squeeze(0).cpu().numpy()
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        return predicted, confidence, cam


def make_overlay(image: Image.Image, cam: np.ndarray) -> np.ndarray:
    base = np.asarray(image.resize((224, 224))).astype(np.float32) / 255.0
    # CNN and Hybrid feature maps are smaller than the input image
    # (typically 7x7), so resize the Grad-CAM map before blending.
    cam_image = Image.fromarray((cam * 255).astype(np.uint8), mode="L")
    cam = np.asarray(cam_image.resize((224, 224), Image.Resampling.BILINEAR)).astype(np.float32) / 255.0
    heatmap = cm.jet(cam)[..., :3]
    return np.clip(0.55 * base + 0.45 * heatmap, 0, 1)


def save_example(
    image: Image.Image,
    cam: np.ndarray,
    title: str,
    path: Path,
) -> None:
    overlay = make_overlay(image, cam)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM attention")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Grad-CAM examples on the test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-name", choices=["cnn", "vit", "hybrid"], required=True)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--search-samples",
        type=int,
        default=3000,
        help="Number of randomly selected test images to inspect (not the full test split).",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    labels = checkpoint.get("labels")
    if not labels:
        labels = ["correct", "no_mask", "mask_chin", "mask_mouth_chin", "mask_nose_mouth"]
    model_name = checkpoint.get("model_name", args.model_name)
    variant = checkpoint.get("variant", args.variant)
    model = build_model(model_name, variant, num_classes=len(labels), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = select_device(args.device)
    model.to(device).eval()
    cam = GradCAM(model, get_target_layer(model_name, model))
    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(ImageConfig().mean, ImageConfig().std)]
    )

    frame = load_frame(args.processed_dir, "test")
    rng = random.Random(args.seed)
    indices = list(range(len(frame)))
    rng.shuffle(indices)
    indices = indices[: min(args.search_samples, len(indices))]

    selected: dict[tuple[int, bool], tuple[int, int, float, np.ndarray, Image.Image, str]] = {}
    rows: list[dict[str, object]] = []
    for index in indices:
        row = frame.iloc[index]
        image = Image.open(row["absolute_path"]).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.enable_grad():
            predicted, confidence, heatmap = cam(tensor, int(row["label_id"]))
        true_id = int(row["label_id"])
        correct = predicted == true_id
        key = (true_id, correct)
        if key not in selected:
            selected[key] = (index, true_id, confidence, heatmap, image.copy(), str(row["absolute_path"]))
        if len(selected) == len(labels) * 2:
            break

    missing = [f"{labels[i]} / {'correct' if ok else 'incorrect'}" for i in range(len(labels)) for ok in (True, False) if (i, ok) not in selected]
    if missing:
        raise RuntimeError(
            "Could not find all requested examples in the random subset. "
            f"Missing: {', '.join(missing)}. Increase --search-samples."
        )

    if args.output_dir is None:
        run_dir = args.checkpoint.parent
        output_dir = run_dir / "gradcam"
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows: list[dict[str, object]] = []
    for true_id in range(len(labels)):
        for correct in (True, False):
            index, true_id, confidence, heatmap, image, source_path = selected[(true_id, correct)]
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.enable_grad():
                predicted, confidence, heatmap = cam(tensor, true_id)
            status = "correct" if correct else "incorrect"
            filename = f"{true_id:02d}_{labels[true_id]}_{status}.png"
            save_example(
                image,
                heatmap,
                f"True: {labels[true_id]} | Predicted: {labels[predicted]} | "
                f"Confidence: {confidence:.3f} | {status.upper()}",
                output_dir / filename,
            )
            result_rows.append(
                {
                    "image": filename,
                    "source_path": source_path,
                    "true_label": labels[true_id],
                    "predicted_label": labels[predicted],
                    "confidence": f"{confidence:.6f}",
                    "status": status,
                }
            )

    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=result_rows[0].keys())
        writer.writeheader()
        writer.writerows(result_rows)
    print(f"Model: {model_name}/{variant}")
    print(f"Device: {device}")
    print(f"Saved {len(result_rows)} Grad-CAM images to {output_dir}")
    print(f"Prediction table: {output_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
