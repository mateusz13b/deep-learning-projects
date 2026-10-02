from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import random
import re
import zipfile

import numpy as np
import pandas as pd

from .config import (
    SENSOR_ACC,
    SENSOR_GYR,
    SENSOR_MAG,
    SPLITS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    AssignmentConfig,
    SensorConfig,
)
from .features import extract_feature_matrix


SENSOR_ALIASES = {
    "ACC": SENSOR_ACC,
    "ACCELEROMETER": SENSOR_ACC,
    "ACCEL": SENSOR_ACC,
    "GYR": SENSOR_GYR,
    "GYRO": SENSOR_GYR,
    "GYROSCOPE": SENSOR_GYR,
    "MAG": SENSOR_MAG,
    "MAGNETOMETER": SENSOR_MAG,
}

CLASS_CODE_TO_LABEL = {
    "1": "concrete",
    "2": "grass",
    "3": "pebbles",
    "4": "sand",
    "5": "paving_stone",
    "6": "synthetic_running_track",
}


@dataclass(slots=True)
class MeasurementRecord:
    measurement_id: str
    label: str
    sensor_paths: dict[str, Path]
    split: str = ""


def extract_archives(raw_root: Path) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    for archive in raw_root.glob("*.zip"):
        target = raw_root / archive.stem
        if target.exists():
            continue
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target_path = target / member.filename
                if not target_path.resolve().is_relative_to(target.resolve()):
                    raise ValueError(f"Unsafe path in archive: {member.filename}")
            zf.extractall(target)


def normalise_sensor_name(value: str) -> str | None:
    upper = re.sub(r"[^A-Za-z]", "", value).upper()
    return SENSOR_ALIASES.get(upper)


def parse_sensor_file(path: Path) -> tuple[str, str, str] | None:
    stem = path.stem
    parts = re.split(r"[_\-\s]+", stem)
    sensor = normalise_sensor_name(parts[0]) if parts else None
    if sensor is None:
        for part in parts:
            sensor = normalise_sensor_name(part)
            if sensor is not None:
                break
    if sensor is None:
        return None

    label = _label_from_path_or_name(path, sensor, parts)
    measurement_id = _measurement_id_from_name(stem, sensor)
    return sensor, label, measurement_id


def _label_from_path_or_name(path: Path, sensor: str, parts: list[str]) -> str:
    sensor_index = next((idx for idx, part in enumerate(parts) if normalise_sensor_name(part) == sensor), 0)
    if len(parts) > sensor_index + 1:
        class_code = parts[sensor_index + 1]
        if class_code in CLASS_CODE_TO_LABEL:
            return CLASS_CODE_TO_LABEL[class_code]

    for parent in path.parents:
        name = parent.name.strip()
        if name and name.lower() not in {"raw", "data", "dataset", "csv", "measurements"}:
            if not any(normalise_sensor_name(token) for token in re.split(r"[_\-\s]+", name)):
                return name

    for part in parts[sensor_index + 1 :]:
        if part:
            return part
    return "unknown"


def _measurement_id_from_name(stem: str, sensor: str) -> str:
    parts = [part for part in re.split(r"[_\-\s]+", stem) if part]
    filtered = [part for part in parts if normalise_sensor_name(part) != sensor]
    return "_".join(filtered) if filtered else stem


def discover_measurements(raw_root: Path, sensors: tuple[str, ...]) -> list[MeasurementRecord]:
    extract_archives(raw_root)
    grouped: dict[tuple[str, str], dict[str, Path]] = {}
    for csv_path in raw_root.rglob("*.csv"):
        parsed = parse_sensor_file(csv_path)
        if parsed is None:
            continue
        sensor, label, measurement_id = parsed
        if sensor not in sensors:
            continue
        grouped.setdefault((label, measurement_id), {})[sensor] = csv_path

    records = [
        MeasurementRecord(measurement_id=measurement_id, label=label, sensor_paths=paths)
        for (label, measurement_id), paths in grouped.items()
        if all(sensor in paths for sensor in sensors)
    ]
    return sorted(records, key=lambda item: (item.label, item.measurement_id))


def assign_splits(records: list[MeasurementRecord], config: AssignmentConfig) -> list[MeasurementRecord]:
    rng = random.Random(config.split.seed)
    by_label: dict[str, list[MeasurementRecord]] = {}
    for record in records:
        by_label.setdefault(record.label, []).append(record)

    output: list[MeasurementRecord] = []
    required = (
        config.split.train_measurements_per_class
        + config.split.val_measurements_per_class
        + config.split.test_measurements_per_class
    )
    for label, label_records in sorted(by_label.items()):
        shuffled = sorted(label_records, key=lambda item: item.measurement_id)
        rng.shuffle(shuffled)
        if len(shuffled) < required:
            raise ValueError(f"Class '{label}' has {len(shuffled)} complete measurements, expected at least {required}")

        train_end = config.split.train_measurements_per_class
        val_end = train_end + config.split.val_measurements_per_class
        for idx, record in enumerate(shuffled[:required]):
            if idx < train_end:
                record.split = TRAIN_SPLIT
            elif idx < val_end:
                record.split = VAL_SPLIT
            else:
                record.split = TEST_SPLIT
            output.append(record)
    return sorted(output, key=lambda item: (item.split, item.label, item.measurement_id))


def records_to_frame(records: list[MeasurementRecord], sensors: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for record in records:
        row = {
            "measurement_id": record.measurement_id,
            "label": record.label,
            "split": record.split,
        }
        for sensor in sensors:
            row[f"{sensor.lower()}_path"] = str(record.sensor_paths[sensor])
        rows.append(row)
    return pd.DataFrame(rows)


def read_sensor_csv(path: Path) -> np.ndarray:
    frame = pd.read_csv(path, header=None)
    if frame.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns in {path}")

    numeric = frame.iloc[:, :3].apply(pd.to_numeric, errors="coerce").dropna()
    if numeric.empty:
        raise ValueError(f"Expected numeric sensor values in {path}")
    return numeric.to_numpy(dtype=np.float32)


def resample_to_length(values: np.ndarray, target_length: int) -> np.ndarray:
    if len(values) == target_length:
        return values
    if len(values) < 2:
        raise ValueError("Cannot resample a signal with fewer than 2 samples")
    old_x = np.linspace(0.0, 1.0, num=len(values), dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, num=target_length, dtype=np.float32)
    channels = [np.interp(new_x, old_x, values[:, channel]) for channel in range(values.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def load_measurement(record: MeasurementRecord, sensor_config: SensorConfig) -> np.ndarray:
    sensor_arrays = []
    target_length = None
    loaded: dict[str, np.ndarray] = {}
    for sensor in sensor_config.sensors:
        arr = read_sensor_csv(record.sensor_paths[sensor])
        loaded[sensor] = arr
        if sensor != SENSOR_MAG:
            target_length = len(arr) if target_length is None else min(target_length, len(arr))

    if target_length is None:
        target_length = max(len(arr) for arr in loaded.values())

    for sensor in sensor_config.sensors:
        arr = loaded[sensor]
        if sensor == SENSOR_MAG or len(arr) != target_length:
            arr = resample_to_length(arr, target_length)
        sensor_arrays.append(arr[:target_length])

    return np.concatenate(sensor_arrays, axis=1).astype(np.float32)


def cut_windows(values: np.ndarray, sensor_config: SensorConfig) -> np.ndarray:
    window_size = sensor_config.window_size
    stride = sensor_config.stride_size
    if len(values) < window_size:
        return np.empty((0, window_size, values.shape[1]), dtype=np.float32)
    windows = [values[start : start + window_size] for start in range(0, len(values) - window_size + 1, stride)]
    return np.stack(windows).astype(np.float32)


def build_split_arrays(
    records: list[MeasurementRecord],
    label_to_id: dict[str, int],
    config: AssignmentConfig,
) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, list[np.ndarray] | list[int] | list[str]]] = {
        split: {"sequence": [], "labels": [], "measurement_ids": []} for split in SPLITS
    }
    for record in records:
        measurement = load_measurement(record, config.sensors)
        windows = cut_windows(measurement, config.sensors)
        if len(windows) == 0:
            continue
        split_out = output[record.split]
        split_out["sequence"].append(windows)
        split_out["labels"].extend([label_to_id[record.label]] * len(windows))
        split_out["measurement_ids"].extend([record.measurement_id] * len(windows))

    arrays: dict[str, dict[str, np.ndarray]] = {}
    for split, payload in output.items():
        sequences = payload["sequence"]
        if sequences:
            x_sequence = np.concatenate(sequences, axis=0).astype(np.float32)
        else:
            x_sequence = np.empty((0, config.sensors.window_size, config.sensors.num_channels), dtype=np.float32)
        x_features = extract_feature_matrix(x_sequence, config.features) if len(x_sequence) else np.empty((0, 0), dtype=np.float32)
        arrays[split] = {
            "x_sequence": x_sequence,
            "x_features": x_features,
            "y": np.asarray(payload["labels"], dtype=np.int64),
            "measurement_ids": np.asarray(payload["measurement_ids"], dtype=object),
        }
    return arrays


def save_processed_data(raw_root: Path, output_dir: Path, config: AssignmentConfig) -> dict[str, object]:
    records = discover_measurements(raw_root, config.sensors.sensors)
    if not records:
        zip_count = len(list(raw_root.rglob("*.zip"))) if raw_root.exists() else 0
        csv_count = len(list(raw_root.rglob("*.csv"))) if raw_root.exists() else 0
        sensors = ", ".join(config.sensors.sensors)
        raise FileNotFoundError(
            f"No complete sensor measurements found under {raw_root}. "
            f"Found {zip_count} zip files and {csv_count} csv files. "
            "Download outdoor_terrain_classification_database.zip from the assignment materials, "
            f"place it in {raw_root}, then run scripts\\prepare_data.py again. "
            f"The current configuration expects complete measurements for sensors: {sensors}."
        )
    records = assign_splits(records, config)
    labels = sorted({record.label for record in records})
    label_to_id = {label: idx for idx, label in enumerate(labels)}

    output_dir.mkdir(parents=True, exist_ok=True)
    index = records_to_frame(records, config.sensors.sensors)
    index.to_csv(output_dir / "measurement_index.csv", index=False)
    (output_dir / "label_map.json").write_text(json.dumps(label_to_id, indent=2, ensure_ascii=False), encoding="utf-8")

    arrays = build_split_arrays(records, label_to_id, config)
    summary = {
        "labels": labels,
        "label_to_id": label_to_id,
        "sensors": list(config.sensors.sensors),
        "window_size": config.sensors.window_size,
        "stride_size": config.sensors.stride_size,
        "num_channels": config.sensors.num_channels,
        "splits": {},
    }
    for split, payload in arrays.items():
        np.savez_compressed(output_dir / f"{split}_windows.npz", **payload)
        summary["splits"][split] = {
            "windows": int(len(payload["y"])),
            "measurements": int(index[index["split"] == split]["measurement_id"].nunique()),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
