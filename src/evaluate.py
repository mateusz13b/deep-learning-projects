from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image, ImageDraw
from tqdm import tqdm

try:
    from .dataset import YoloDetectionDataset, collate_fn
except ImportError:  # direct execution: python src/evaluate.py
    from dataset import YoloDetectionDataset, collate_fn


def iou_one_to_many(box, boxes):
    if len(boxes) == 0:
        return torch.empty((0,), dtype=torch.float32)
    boxes = torch.as_tensor(boxes, dtype=torch.float32)
    box = torch.as_tensor(box, dtype=torch.float32)
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_box = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_boxes = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    return intersection / (area_box + area_boxes - intersection + 1e-9)


def precision_recall_data(predictions, references, class_id, iou_threshold=0.5):
    detections = []
    total_gt = 0
    matched_gt = [set() for _ in references]
    for image_index, reference in enumerate(references):
        gt_mask = reference["labels"] == class_id
        total_gt += int(gt_mask.sum())
        prediction = predictions[image_index]
        pred_mask = (prediction["labels"] == class_id)
        for box, score in zip(prediction["boxes"][pred_mask], prediction["scores"][pred_mask]):
            detections.append((float(score), image_index, box.tolist()))
    detections.sort(key=lambda item: item[0], reverse=True)
    tp, fp, scores = [], [], []
    for score, image_index, box in detections:
        reference = references[image_index]
        gt_boxes = reference["boxes"][reference["labels"] == class_id]
        overlaps = iou_one_to_many(box, gt_boxes)
        best_iou, best_index = (float(overlaps.max()), int(overlaps.argmax())) if len(overlaps) else (0.0, -1)
        if best_iou >= iou_threshold and best_index not in matched_gt[image_index]:
            matched_gt[image_index].add(best_index)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
        scores.append(score)
    cumulative_tp = torch.tensor(tp, dtype=torch.float32).cumsum(0) if tp else torch.tensor([])
    cumulative_fp = torch.tensor(fp, dtype=torch.float32).cumsum(0) if fp else torch.tensor([])
    precision = (cumulative_tp / (cumulative_tp + cumulative_fp).clamp(min=1)).tolist()
    recall = (cumulative_tp / max(total_gt, 1)).tolist()
    return scores, precision, recall, total_gt


def threshold_metrics(predictions, references, class_ids, threshold=0.25, iou_threshold=0.5):
    tp = fp = fn = 0
    for prediction, reference in zip(predictions, references):
        keep = prediction["scores"] >= threshold
        pred_boxes = prediction["boxes"][keep]
        pred_labels = prediction["labels"][keep]
        used = set()
        for box, label in zip(pred_boxes, pred_labels):
            candidates = torch.where(reference["labels"] == label)[0]
            overlaps = iou_one_to_many(box, reference["boxes"][candidates])
            if len(overlaps) and float(overlaps.max()) >= iou_threshold and int(candidates[int(overlaps.argmax())]) not in used:
                used.add(int(candidates[int(overlaps.argmax())]))
                tp += 1
            else:
                fp += 1
        fn += len(reference["boxes"]) - len(used)
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Faster R-CNN with COCO-style mAP.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/yolo")
    parser.add_argument("--device", default=None)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--save-images", type=int, default=20,
                        help="Number of annotated test images to save")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False. Use --device cpu or install CUDA PyTorch.")
    print(f"Evaluating Faster R-CNN on test split using {device}...")
    model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=512, max_size=512)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 5)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device).eval()
    loader = DataLoader(YoloDetectionDataset(Path(args.data_root) / "test"), batch_size=2,
                        shuffle=False, num_workers=0, collate_fn=collate_fn)
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    output_dir = Path("results/fasterrcnn_eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = ["burr", "circular_cavity", "excess_material", "scratch"]
    saved_images = 0
    all_predictions, all_references = [], []
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(tqdm(loader, desc="test", unit="batch"), 1):
            outputs = model([image.to(device) for image in images])
            predictions = [{k: v.cpu() for k, v in output.items()} for output in outputs]
            references = [{k: v.cpu() for k, v in target.items() if k in {"boxes", "labels"}} for target in targets]
            metric.update(predictions, references)
            all_predictions.extend(predictions)
            all_references.extend(references)
            for target, prediction in zip(targets, predictions):
                if saved_images >= args.save_images:
                    break
                source = Image.open(target["path"]).convert("RGB").resize((512, 512))
                draw = ImageDraw.Draw(source)
                for box, label in zip(target["boxes"].tolist(), target["labels"].tolist()):
                    draw.rectangle(box, outline="green", width=2)
                    draw.text((box[0], box[1]), f"GT {class_names[label - 1]}", fill="green")
                keep = prediction["scores"] >= args.score_threshold
                for box, label, score in zip(prediction["boxes"][keep].tolist(),
                                              prediction["labels"][keep].tolist(),
                                              prediction["scores"][keep].tolist()):
                    draw.rectangle(box, outline="red", width=2)
                    draw.text((box[0], box[1]), f"P {class_names[label - 1]} {score:.2f}", fill="red")
                source.save(output_dir / f"test_{saved_images:03d}.jpg")
                saved_images += 1
            print(f"processed batch {batch_index}/{len(loader)}")
    values = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in metric.compute().items()}
    threshold_result = threshold_metrics(all_predictions, all_references, range(1, 5), args.score_threshold)
    values["precision_at_threshold_iou_50"] = threshold_result["precision"]
    values["recall_at_threshold_iou_50"] = threshold_result["recall"]
    values["score_threshold"] = args.score_threshold
    values["pr_iou_threshold"] = 0.5
    values.update({key: threshold_result[key] for key in ("true_positives", "false_positives", "false_negatives")})
    Path("results").mkdir(exist_ok=True)
    Path("results/fasterrcnn_metrics.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    names = [class_names[i - 1] for i in values["classes"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(["mAP@.5:.95", "mAP@.5", "mAP@.75"],
                [values["map"], values["map_50"], values["map_75"]])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Faster R-CNN: overall metrics")
    axes[0].set_ylabel("score")
    axes[1].bar(names, values["map_per_class"], label="AP")
    axes[1].bar(names, values["mar_100_per_class"], alpha=0.65, label="Recall@100")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Metrics by class")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "metrics.png", dpi=160)
    plt.close(fig)
    pr_rows = []
    plt.figure(figsize=(8, 6))
    for class_id, class_name in enumerate(class_names, 1):
        scores, precision, recall, total_gt = precision_recall_data(
            all_predictions, all_references, class_id, iou_threshold=0.5)
        for score, p, r in zip(scores, precision, recall):
            pr_rows.append({"class": class_name, "score": score, "precision": p, "recall": r})
        if recall:
            plt.plot(recall, precision, label=f"{class_name} (n={total_gt})")
    pd = __import__("pandas")
    pd.DataFrame(pr_rows).to_csv(output_dir / "precision_recall_curve.csv", index=False)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Faster R-CNN: Precision-Recall curve (IoU=0.5)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close()
    print(f"Saved metrics: results/fasterrcnn_metrics.json")
    print(f"Saved plots and {saved_images} annotated images: {output_dir}")
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
