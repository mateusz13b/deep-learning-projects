# Deep Learning Projects

Coursework repository for deep learning and neural network assignments.

Each project is stored in its own branch to keep dependencies, datasets, scripts, and reports cleanly separated.

## Branches

| Branch | Project | Description |
| --- | --- | --- |
| `vehicles` | HNS Project 1 | Vehicle image classification using ResNet50, ResNet50 + CBAM, ConvNeXt-Tiny, Swin-Tiny, and CoAtNet |
| `terrain` | HNS Assignment 1 | Terrain classification from inertial sensor data using SVM, MLP, LSTM, and 1D CNN |
| `defects-detection` | HNS Assignment 2 | Washer defect detection using YOLO11s and Faster R-CNN with PyTorch |
| `medical-mask-recognition` | HNS Project 2 | Real-time medical mask recognition with CNN, ViT, Hybrid models, YuNet face detection, and Grad-CAM analysis |
| `speech-recognition-playground` | Engineering practice | Voice command recognition on Google Speech Commands using a 1D CNN, CNN + LSTM, and a spectrogram CNN |

## How To Use

Clone the repository:

```bash
git clone https://github.com/mateusz13b/deep-learning-projects.git
cd deep-learning-projects
```

To work with a specific project, switch to its branch. For example:

```bash
git switch medical-mask-recognition
