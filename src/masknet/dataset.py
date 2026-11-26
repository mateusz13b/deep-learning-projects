from __future__ import annotations

from pathlib import Path
import json

import pandas as pd
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    Dataset = object  # type: ignore[assignment,misc]
    transforms = None

from .config import ImageConfig


def load_labels(processed_dir: Path) -> list[str]:
    mapping = json.loads((processed_dir / "label_map.json").read_text(encoding="utf-8"))
    return [label for label, _ in sorted(mapping.items(), key=lambda item: item[1])]


def build_transforms(image_config: ImageConfig, train: bool):
    if transforms is None:
        raise ModuleNotFoundError("torchvision")
    operations = []
    if train:
        operations.extend(
            [
                transforms.RandomResizedCrop(
                    image_config.image_size,
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
            ]
        )
    else:
        operations.append(transforms.Resize((image_config.image_size, image_config.image_size)))
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(image_config.mean, image_config.std),
        ]
    )
    return transforms.Compose(operations)


class MaskImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_config: ImageConfig, train: bool = False) -> None:
        if torch is None:
            raise ModuleNotFoundError("torch")
        self.frame = frame.reset_index(drop=True)
        self.transform = build_transforms(image_config, train=train)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["absolute_path"]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, int(row["label_id"])


def load_frame(processed_dir: Path, split: str, limit: int = 0) -> pd.DataFrame:
    path = processed_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared split: {path}. Run scripts/prepare_data.py first.")
    frame = pd.read_csv(path)
    if limit > 0:
        frame = frame.iloc[:limit].copy()
    return frame

