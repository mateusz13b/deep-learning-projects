# HNS Project 1 - Vehicle Image Classification

> Transfer-learning benchmark for vehicle image classification with CNN, attention-CNN, optimized CNN, visual transformer, and hybrid architectures.

## Overview

This repository contains a reproducible Python pipeline for **HNS Projekt c. 1**. The assigned dataset is **Vehicles Dataset** with six image classes:

- car
- bus
- bicycle
- motorcycle
- van
- pickup

The project compares five model families required by the assignment:

| Code | Architecture family | Implementation |
| --- | --- | --- |
| M1 | CNN baseline | `resnet50` |
| M2 | CNN + attention | `resnet50_cbam` |
| M3 | Optimized CNN | `convnext_tiny` |
| M4 | Visual transformer | `swin_tiny` |
| M5 | Hybrid model | `coatnet` |

All deep models are loaded through [`timm`](https://github.com/huggingface/pytorch-image-models) and trained with transfer learning.

## What The Pipeline Does

- creates a stratified **80/10/10 train/validation/test split**
- trains each model with validation and early stopping
- saves the best checkpoint by validation accuracy
- evaluates models on a held-out test split
- reports `accuracy`, `precision`, `recall`, and `F1`
- saves confusion matrices and prediction CSV files
- supports Grad-CAM visual explanations for CNN-like models
- supports a gradual unfreezing experiment for transfer learning analysis
- summarizes repeated runs as `mean +/- std`

## Project Structure

```text
.
├── configs/
│   └── base.yaml
├── data/
│   ├── archives/      # local zip files, ignored by git
│   ├── raw/           # extracted class folders, ignored by git
│   └── processed/     # generated splits, ignored by git
├── outputs/           # checkpoints, metrics, plots, ignored by git
├── src/
│   ├── data.py
│   ├── explain.py
│   ├── metrics.py
│   ├── models.py
│   └── utils.py
├── prepare_data.py
├── train.py
├── test.py
├── run_experiments.py
└── summarize_results.py
```

## Setup

Create an environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check CUDA before training:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is not detected, install a CUDA-enabled PyTorch build from the official PyTorch installation selector.

## Dataset Layout

Put the six downloaded archives into:

```text
data/archives/
```

Extract them into class folders under:

```text
data/raw/
  car/
  bus/
  bicycle/
  motorcycle/
  van/
  pickup/
```

Folder names may differ; the code detects class names automatically from `data/raw/<class_name>/`.

## 1. Prepare Split

```powershell
python prepare_data.py --raw-data-dir data/raw
```

This creates:

```text
data/processed/splits.csv
```

The same split is reused by every model and every seed.

## 2. Train A Model

```powershell
python train.py --model-name resnet50 --seed 42
```

Available model names:

```text
resnet50
resnet50_cbam
convnext_tiny
swin_tiny
coatnet
```

Training artifacts are saved to:

```text
outputs/runs/<model_name>/seed_<seed>/
```

## 3. Evaluate A Checkpoint

```powershell
python test.py --checkpoint outputs/runs/resnet50/seed_42/best.pt
```

The test step saves:

- `test_metrics.json`
- `test_predictions.csv`
- `confusion_matrix.png`

For Grad-CAM examples:

```powershell
python test.py --checkpoint outputs/runs/resnet50/seed_42/best.pt --gradcam
```

Grad-CAM is configured for:

- `resnet50`
- `resnet50_cbam`
- `convnext_tiny`

## 4. Run Required Repeated Experiments

The assignment asks for three repeated runs per model. Use seeds `42`, `43`, and `44`:

```powershell
python train.py --model-name resnet50 --seed 42
python train.py --model-name resnet50 --seed 43
python train.py --model-name resnet50 --seed 44
```

Repeat the same pattern for the other four models.

After testing all checkpoints, build the final summary table:

```powershell
python summarize_results.py
```

## 5. Gradual Unfreezing Experiment

To demonstrate the effect of fine-tuning pretrained layers:

```powershell
python train.py --model-name resnet50 --seed 42 --freeze-backbone --unfreeze-at-epoch 5
```

This first trains only the classifier/head layers, then unfreezes the full backbone with a smaller learning rate.

## 6. Augmentation Experiment

Train the same model once with augmentation and once without augmentation:

```powershell
python train.py --model-name resnet50 --seed 42
python train.py --model-name resnet50 --seed 42 --no-augment
```

Compare test metrics and validation curves to discuss the effect of augmentation.

## Outputs For The Final Report

Useful files for documentation and presentation:

- `outputs/runs/*/history.csv`
- `outputs/runs/*/learning_curves.png`
- `outputs/runs/*/test_metrics.json`
- `outputs/runs/*/confusion_matrix.png`
- `outputs/runs/*/gradcam/*.png`
- `outputs/tables/summary_mean_std.csv`

## Notes

Large local artifacts are intentionally ignored by git:

- raw image archives
- extracted datasets
- generated splits
- checkpoints
- training outputs

This keeps the repository clean while preserving full reproducibility through scripts and configuration.
