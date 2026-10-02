from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


SENSOR_ACC = "ACC"
SENSOR_GYR = "GYR"
SENSOR_MAG = "MAG"

TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
TEST_SPLIT = "test"
SPLITS = (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)

MODEL_SVM = "svm"
MODEL_MLP = "mlp"
MODEL_LSTM = "lstm"
MODEL_CNN = "cnn"
MODEL_NAMES = (MODEL_SVM, MODEL_MLP, MODEL_LSTM, MODEL_CNN)

VARIANT_SMALL = "small"
VARIANT_MEDIUM = "medium"
VARIANT_DROPOUT = "dropout"
VARIANT_BILSTM = "bilstm"
VARIANT_CONV_LSTM = "conv-lstm"
MODEL_VARIANTS = (VARIANT_SMALL, VARIANT_MEDIUM, VARIANT_DROPOUT, VARIANT_BILSTM, VARIANT_CONV_LSTM)


@dataclass(slots=True)
class SensorConfig:
    sensors: tuple[str, ...] = (SENSOR_ACC, SENSOR_GYR)
    sample_rate_hz: int = 400
    window_seconds: float = 1.0
    stride_seconds: float = 0.5
    axes: tuple[str, ...] = ("x", "y", "z")

    @property
    def window_size(self) -> int:
        return int(self.sample_rate_hz * self.window_seconds)

    @property
    def stride_size(self) -> int:
        return int(self.sample_rate_hz * self.stride_seconds)

    @property
    def num_channels(self) -> int:
        return len(self.sensors) * len(self.axes)


@dataclass(slots=True)
class SplitConfig:
    train_measurements_per_class: int = 10
    val_measurements_per_class: int = 2
    test_measurements_per_class: int = 2
    seed: int = 42


@dataclass(slots=True)
class FeatureConfig:
    zero_crossing_threshold: float = 0.0
    slope_sign_threshold: float = 0.0
    willison_threshold: float = 0.05


@dataclass(slots=True)
class TrainingConfig:
    model_name: str = MODEL_CNN
    variant: str = VARIANT_MEDIUM
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    max_train_samples: int = 0
    max_val_samples: int = 0


@dataclass(slots=True)
class ExperimentConfig:
    repeats: int = 5
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    learning_rates: tuple[float, ...] = (1e-2, 1e-3, 1e-4)
    batch_sizes: tuple[int, ...] = (16, 32, 64)
    epochs_grid: tuple[int, ...] = (10, 15, 20)
    variants: tuple[str, ...] = MODEL_VARIANTS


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
class AssignmentConfig:
    sensors: SensorConfig = field(default_factory=SensorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)
