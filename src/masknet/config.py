from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TRAIN = "train"
VAL = "val"
TEST = "test"
SPLITS = (TRAIN, VAL, TEST)
LABELS = ("correct", "no_mask", "mask_chin", "mask_mouth_chin", "mask_nose_mouth")


@dataclass(slots=True)
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


@dataclass(slots=True)
class ImageConfig:
    image_size: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(slots=True)
class TrainingConfig:
    model_name: str = "cnn"
    variant: str = "baseline"
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    min_learning_rate: float = 1e-6
    early_stopping_patience: int = 5
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    pretrained: bool = False
    max_train_samples: int = 0
    max_val_samples: int = 0


@dataclass(slots=True)
class ProjectPaths:
    root: Path

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def checkpoints(self) -> Path:
        return self.results / "checkpoints"

    @property
    def metrics(self) -> Path:
        return self.results / "metrics"

    @property
    def plots(self) -> Path:
        return self.results / "plots"


@dataclass(slots=True)
class ProjectConfig:
    split: SplitConfig = field(default_factory=SplitConfig)
    image: ImageConfig = field(default_factory=ImageConfig)

