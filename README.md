# Zadanie 2: detekcia defektov podložiek

Workflow uses the Roboflow YOLO dataset in `data/yolo`, YOLO11s as the main detector, and Faster R-CNN ResNet50-FPN v2 as the PyTorch comparison model.

## Results at a glance

The project combines a fast one-stage YOLO detector with a two-stage Faster
R-CNN reference pipeline for detecting washer defects. The repository also
contains a small GUI for trying both models on 25 real `512x512` photographs.

| What to inspect | Where |
|---|---|
| Qualitative reference collage | [`reference_detection_collage.jpg`](docs/reference_results/reference_detection_collage.jpg) |
| Detection metrics overview | [`reference_metrics.png`](docs/reference_results/reference_metrics.png) |
| Precision--recall overview | [`reference_precision_recall.png`](docs/reference_results/reference_precision_recall.png) |
| All 20 annotated reference images | [`docs/reference_results/`](docs/reference_results/) |

### Qualitative reference

The collage is a visual reference artifact from the evaluation workflow. It
is intentionally labelled as a **reference visualization**, not as a claim
that every image represents the final output of one particular model or
checkpoint. It shows the kind of defects and localization quality that can be
inspected in the project.

![Reference detection collage](docs/reference_results/reference_detection_collage.jpg)

### Evaluation plots

![Reference metrics](docs/reference_results/reference_metrics.png)

![Reference precision-recall curve](docs/reference_results/reference_precision_recall.png)

The complete Slovak report is assembled locally in `report/main.tex`, and the
interactive real-photo tester is implemented in
[`src/real_test_app.py`](src/real_test_app.py).

## Install

Install a PyTorch/torchvision pair matching the available CUDA runtime first, then:

```powershell
python -m pip install -r requirements.txt
```

## Train

```powershell
python -m src.train_yolo --name yolo11s_noaug --no-aug --epochs 100 --imgsz 512 --batch 16
python -m src.train_yolo --name yolo11s_aug --epochs 100 --imgsz 512 --batch 16
python -m src.train_fasterrcnn --epochs 30 --batch 2 --device cuda
```

Faster R-CNN uses box-aware training augmentation: random horizontal and
vertical flips, random rotations by multiples of 90 degrees, and moderate
brightness/contrast/saturation/hue changes. Evaluation is performed without
augmentation. It uses validation mAP@0.5 for early stopping with the same
default patience of 25 epochs as YOLO. Use `--no-aug` only for an ablation run.

For a fresh retraining after enabling these augmentations:

```powershell
python -m src.train_yolo --name yolo11s_noaug_v2 --no-aug --epochs 100 --imgsz 512 --batch 16 --device 0
python -m src.train_yolo --name yolo11s_aug_v2 --epochs 100 --imgsz 512 --batch 16 --device 0
python -m src.train_fasterrcnn --epochs 30 --batch 2 --device cuda --patience 25
```

Faster R-CNN can also continue from the saved checkpoint:

```powershell
python -m src.train_fasterrcnn --resume experiments/fasterrcnn/last.pt --epochs 30 --batch 2 --device 0
```

To continue interrupted YOLO training from a checkpoint:

```powershell
python -m src.train_yolo --resume runs/detect/experiments/yolo/yolo11s_aug/weights/last.pt --name yolo11s_aug_resume --device 0
```

Use `--device cpu` when CUDA is unavailable. YOLO results and plots are written under `experiments/yolo`; Faster R-CNN writes `experiments/fasterrcnn/last.pt`.

## Evaluate Faster R-CNN

```powershell
python -m src.evaluate --checkpoint experiments/fasterrcnn/last.pt --device 0
```

The Roboflow labels include empty files for good images; these are preserved as negative examples.

## Selected 20-image inference

After training the augmented YOLO model:

```powershell
python -m src.infer_yolo --weights experiments/yolo/yolo11s_aug/weights/best.pt --device 0
```

The script selects five test images containing each of the four defect classes,
saves annotated predictions, and writes `results/yolo_selected/predictions.csv`.

## Real photos: crop and GUI testing

Original photos are expected in `data/test/{burr,cavity,excess,good,scratch}`.
The crop command finds the washer position automatically and writes square
`512x512` copies to `data/test_512` without changing the originals:

```powershell
python -m src.crop_real_images --input data/test --output data/test_512 --preview
```

Run the graphical tester with Faster R-CNN:

```powershell
python -m src.real_test_app --model fasterrcnn --device cuda
```

Or use YOLO11s:

```powershell
python -m src.real_test_app --model yolo --device cuda
```

The app displays the current image with predicted bounding boxes and confidence,
allows navigation through all 25 photos, and saves annotated outputs under
`results/real_test/<model>/`.
