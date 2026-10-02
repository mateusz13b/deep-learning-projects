from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ModuleNotFoundError:  # pragma: no cover
    torch = None

    class Dataset:  # type: ignore[override]
        pass


@dataclass(slots=True)
class WindowBundle:
    x_sequence: np.ndarray
    x_features: np.ndarray
    y: np.ndarray
    labels: list[str]


def load_labels(processed_dir: Path) -> list[str]:
    label_map = json.loads((processed_dir / "label_map.json").read_text(encoding="utf-8"))
    return [label for label, _ in sorted(label_map.items(), key=lambda item: item[1])]


def load_split(processed_dir: Path, split: str) -> WindowBundle:
    path = processed_dir / f"{split}_windows.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared split: {path}")
    data = np.load(path, allow_pickle=True)
    return WindowBundle(
        x_sequence=data["x_sequence"].astype(np.float32),
        x_features=data["x_features"].astype(np.float32),
        y=data["y"].astype(np.int64),
        labels=load_labels(processed_dir),
    )


def limit_bundle(bundle: WindowBundle, limit: int) -> WindowBundle:
    if limit <= 0:
        return bundle
    return WindowBundle(
        x_sequence=bundle.x_sequence[:limit],
        x_features=bundle.x_features[:limit],
        y=bundle.y[:limit],
        labels=bundle.labels,
    )


class FeatureDataset(Dataset):
    def __init__(self, bundle: WindowBundle) -> None:
        self.x = bundle.x_features
        self.y = bundle.y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        if torch is None:
            raise ModuleNotFoundError("torch")
        return torch.from_numpy(self.x[index]).float(), torch.tensor(self.y[index], dtype=torch.long)


class SequenceDataset(Dataset):
    def __init__(self, bundle: WindowBundle, channels_first: bool = False) -> None:
        self.x = bundle.x_sequence
        self.y = bundle.y
        self.channels_first = channels_first

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        if torch is None:
            raise ModuleNotFoundError("torch")
        x = self.x[index]
        if self.channels_first:
            x = np.transpose(x, (1, 0))
        return torch.from_numpy(x).float(), torch.tensor(self.y[index], dtype=torch.long)

