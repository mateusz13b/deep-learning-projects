# HNS Project 2 - Face Mask Correctness Classification

This project classifies a cropped face into five classes:

- `correct` - the mask is worn correctly;
- `no_mask` - no mask is present;
- `mask_chin` - the mask is worn only on the chin;
- `mask_mouth_chin` - the nose is uncovered;
- `mask_nose_mouth` - the chin is uncovered.

The dataset is based on MaskedFace-Net. The current stage prepares the data and
the complete experiment pipeline. The model implementations are intentionally
kept for the next step, after we agree on the CNN, ViT and hybrid architectures.

## Planned models

| Model family | Candidate | Role |
| --- | --- | --- |
| CNN | ResNet18 or MobileNetV3-Small | strong and fast convolutional baseline |
| ViT | ViT-Tiny/Small with pretrained weights | transformer comparison |
| Hybrid | CNN backbone + transformer encoder | local features plus global attention |

The final choice will be recorded together with the exact pretrained-weight
and fine-tuning settings.

## Project structure

```text
.
├── data/
│   ├── raw/
│   │   ├── CMFD/              # correctly masked faces
│   │   ├── IMFD/              # three incorrect-mask subtypes
│   │   └── Medical mask/      # source annotations for no-mask crops
│   └── processed/             # generated manifest and split files
├── results/
│   ├── runs/                  # isolated outputs for every model and seed
│   │   └── cnn/baseline/seed_42/
│   │       ├── checkpoint.pt
│   │       ├── history.json
│   │       ├── val_metrics.json
│   │       ├── test_metrics.json
│   │       ├── confusion_matrix.csv
│   │       └── plots/
│   └── metrics/               # aggregate repeated-experiment tables
├── scripts/                   # command-line entry points
├── src/masknet/               # reusable package code
└── pyproject.toml
```

## Installation

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

## Data preparation

The raw folders must be present at `data/raw/CMFD`, `data/raw/IMFD` and the
downloaded `data/raw/Medical mask/Medical Mask/{images,annotations}` folder.

```powershell
python scripts/prepare_data.py --seed 42
```

The command creates:

- `data/processed/manifest.csv`;
- `data/processed/train.csv`;
- `data/processed/val.csv`;
- `data/processed/test.csv`;
- `data/processed/label_map.json`;
- `data/processed/summary.json`.

The command extracts the `face_no_mask` bounding boxes from the Medical mask
annotations and creates cropped face images under `data/processed/no_mask_crops`.
The split is 70/15/15 and is grouped by the source image identifier. This
prevents related variants or multiple faces from the same source image from
appearing in different splits. Class-weighted loss is used during training to
reduce the effect of the naturally rare incorrect-mask subtypes.

## Training and evaluation

The main commands are:

```powershell
python scripts/train.py --model-name cnn --epochs 20
python scripts/evaluate.py --model-name cnn
python scripts/run_experiments.py --models cnn vit hybrid --repeats 5
```

By default the first run does not download external weights. For the CNN and
hybrid backbone, ImageNet transfer learning can be enabled with:

```powershell
python scripts/train.py --model-name cnn --pretrained --epochs 20
```

The pipeline saves accuracy, macro precision, macro recall, F1-score,
per-class metrics, confusion matrices and learning curves inside the
corresponding model/seed directory. Repeated-experiment aggregate tables are
saved in `results/metrics/`.

