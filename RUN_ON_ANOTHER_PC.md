# Face Mask Recognition — portable run guide

## Requirements

- Windows 10/11
- Python 3.11
- Working webcam
- NVIDIA GPU is optional; the application also runs on CPU

## Installation

Open PowerShell in the project folder and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

If PowerShell blocks activation, run the application with the interpreter directly:

```powershell
.venv\Scripts\python.exe scripts\app.py --checkpoint results\runs\cnn\fmld_mafa_pretrained\seed_88\checkpoint.pt --face-model models\face_detection_yunet_2023mar.onnx --model-name cnn --variant fmld_mafa_pretrained --camera 0 --device auto --smoothing 1
```

## Start the application

After activating the environment:

```powershell
python scripts\app.py --checkpoint results\runs\cnn\fmld_mafa_pretrained\seed_88\checkpoint.pt --face-model models\face_detection_yunet_2023mar.onnx --model-name cnn --variant fmld_mafa_pretrained --camera 0 --device auto --smoothing 1
```

The application opens the webcam, detects multiple faces, classifies each face
into five classes and displays an English label next to the face rectangle.

Press `Q` or `Esc` to close the application.

## Labels

- `Mask correct`
- `No mask`
- `Mask on chin`
- `Mask below nose`
- `Mask above mouth`

## GPU

Use `--device cuda` for an NVIDIA CUDA installation. Use `--device cpu` if CUDA
is unavailable. `--device auto` selects CUDA when PyTorch can see it and falls
back to CPU otherwise.

The included checkpoint is the CNN/ResNet18 model trained with ImageNet
pretrained weights, FMLD/MAFA data and seed 88.
