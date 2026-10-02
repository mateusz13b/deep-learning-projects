# HNS Assignment 1 - Terrain Classification From Inertial Sensors

> A clean machine-learning pipeline for terrain recognition using windowed inertial sensor signals.

## Overview

This repository contains a Python implementation for **HNS Zadanie 1**. The task is to classify terrain classes from time-series measurements recorded by inertial sensors.

The pipeline compares four model families:

| Model | Type | Purpose |
| --- | --- | --- |
| `svm` | classical ML baseline | strong and interpretable non-neural baseline |
| `mlp` | feed-forward neural network | dense baseline on flattened windows |
| `lstm` | recurrent neural network | temporal sequence modeling |
| `cnn` | 1D convolutional network | local temporal pattern extraction |

The implementation is structured as a reusable package under `src/hns/`, with thin CLI wrappers in `scripts/`.

## Assignment Rules Covered

- use at least two sensors, by default `ACC + GYR`
- split data by original measurement, not by generated windows
- cut measurements into `1 s` windows with `0.5 s` stride
- use `10` measurements for train, `2` for validation, and `2` for test per terrain class
- report assignment metrics: `accuracy`, `precision`, and `recall`
- save confusion matrices for evaluated models
- keep raw data and generated results outside git

## Project Structure

```text
.
├── data/
│   ├── raw/             # extracted dataset, ignored by git
│   └── processed/       # generated windows and metadata, ignored by git
├── results/
│   ├── checkpoints/     # trained model artifacts, ignored by git
│   ├── metrics/         # evaluation JSON/CSV files, ignored by git
│   └── plots/           # confusion matrices and learning curves, ignored by git
├── scripts/             # user-facing command wrappers
├── src/hns/             # package code
├── metrics_comparison.tex
├── metrics_comparison.pdf
└── pyproject.toml
```

## Setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

The package also installs console commands:

```powershell
hns-prepare
hns-train
hns-evaluate
hns-experiments
```

## 1. Prepare Data

Put the extracted terrain dataset under:

```text
data/raw/
```

Then run:

```powershell
python scripts/prepare_data.py
```

or:

```powershell
hns-prepare
```

Generated files:

- `data/processed/measurement_index.csv`
- `data/processed/label_map.json`
- `data/processed/train_windows.npz`
- `data/processed/val_windows.npz`
- `data/processed/test_windows.npz`

## 2. Train Models

Train the classical baseline:

```powershell
python scripts/train.py --model-name svm
```

Train neural models:

```powershell
python scripts/train.py --model-name mlp --epochs 20
python scripts/train.py --model-name lstm --epochs 20
python scripts/train.py --model-name cnn --epochs 20
```

Available model names:

```text
svm
mlp
lstm
cnn
```

Available variants:

- `small`
- `medium`
- `dropout`
- `bilstm` for `lstm`: bidirectional LSTM with mean/max temporal pooling
- `conv-lstm` for `lstm`: Conv1D frontend followed by bidirectional LSTM with mean/max temporal pooling

Example:

```powershell
python scripts/train.py --model-name cnn --variant medium --learning-rate 0.001 --batch-size 32 --epochs 20
```

Stronger LSTM variants:

```powershell
python scripts/train.py --model-name lstm --variant bilstm --epochs 40 --batch-size 16 --learning-rate 0.001
python scripts/train.py --model-name lstm --variant conv-lstm --epochs 50 --batch-size 16 --learning-rate 0.0005
```

## 3. Evaluate

```powershell
python scripts/evaluate.py --model-name cnn
```

or:

```powershell
hns-evaluate --model-name cnn
```

Outputs are saved in:

- `results/metrics/`
- `results/plots/`

Evaluation also creates learning-history plots when a matching history file exists:

- `results/plots/<model>_<variant>_loss.png`
- `results/plots/<model>_<variant>_accuracy.png`

## 4. Recommended Workflow

First validate the whole pipeline with tiny limits:

```powershell
python scripts/prepare_data.py
python scripts/train.py --model-name svm
python scripts/train.py --model-name mlp --epochs 2 --max-train-samples 64 --max-val-samples 32
python scripts/evaluate.py --model-name mlp --max-test-samples 32
```

Then run full experiments:

```powershell
python scripts/run_experiments.py
```

## Report Artifact

The repository includes a LaTeX comparison document:

- `metrics_comparison.tex`
- `metrics_comparison.pdf`

It is intended as a compact report artifact for model comparison and assignment documentation.

## Notes

Large and generated artifacts are intentionally ignored by git:

- raw terrain dataset
- processed window arrays
- model checkpoints
- generated plots and metrics
- LaTeX auxiliary files

This keeps the branch small, readable, and reproducible.
