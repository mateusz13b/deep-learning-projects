# Deep Learning Projects

Coursework repository for deep learning and neural network assignments.

Each project is stored in its own branch to keep dependencies, datasets,
scripts and reports separated.

## Branches

| Branch | Project | Description |
| --- | --- | --- |
| `proj1` | HNS Project 1 | Vehicle image classification |
| `zad1` | HNS Assignment 1 | Terrain classification from inertial sensor data |
| `defects-detection` | HNS Assignment 2 | Washer defect detection using YOLO11s and Faster R-CNN |

## Zadanie 2: detekcia defektov podložiek

Workflow uses the Roboflow YOLO dataset in `data/yolo`, YOLO11s as the main detector, and Faster R-CNN ResNet50-FPN v2 as the PyTorch comparison model.

## Install

Install a PyTorch/torchvision pair matching the available CUDA runtime first, then:

```powershell
python -m pip install -r requirements.txt
```

## Train

```powershell
python -m src.train_yolo --name yolo11s_noaug --no-aug --epochs 100 --imgsz 512 --batch 16
python -m src.train_yolo --name yolo11s_aug --epochs 100 --imgsz 512 --batch 16
python -m src.train_fasterrcnn --epochs 30 --batch 2 --device 0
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
