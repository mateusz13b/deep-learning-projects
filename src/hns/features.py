from __future__ import annotations

import numpy as np

from .config import FeatureConfig


FEATURE_NAMES = ("mav", "nzc", "nssc", "rms", "wl", "wamp", "max", "min", "ptp")


def mean_absolute_value(x: np.ndarray) -> float:
    return float(np.mean(np.abs(x)))


def zero_crossings(x: np.ndarray, threshold: float = 0.0) -> float:
    prev = x[:-1]
    curr = x[1:]
    changed = np.sign(prev) != np.sign(curr)
    large_enough = np.abs(curr - prev) >= threshold
    return float(np.sum(changed & large_enough))


def slope_sign_changes(x: np.ndarray, threshold: float = 0.0) -> float:
    diff1 = x[1:-1] - x[:-2]
    diff2 = x[1:-1] - x[2:]
    changed = (diff1 * diff2) > 0
    large_enough = (np.abs(diff1) >= threshold) | (np.abs(diff2) >= threshold)
    return float(np.sum(changed & large_enough))


def root_mean_square(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def waveform_length(x: np.ndarray) -> float:
    return float(np.sum(np.abs(np.diff(x))))


def willison_amplitude(x: np.ndarray, threshold: float = 0.05) -> float:
    return float(np.sum(np.abs(np.diff(x)) >= threshold))


def extract_channel_features(x: np.ndarray, config: FeatureConfig | None = None) -> list[float]:
    cfg = config or FeatureConfig()
    x = np.asarray(x, dtype=np.float32)
    maximum = float(np.max(x))
    minimum = float(np.min(x))
    return [
        mean_absolute_value(x),
        zero_crossings(x, cfg.zero_crossing_threshold),
        slope_sign_changes(x, cfg.slope_sign_threshold),
        root_mean_square(x),
        waveform_length(x),
        willison_amplitude(x, cfg.willison_threshold),
        maximum,
        minimum,
        maximum - minimum,
    ]


def extract_window_features(window: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    if window.ndim != 2:
        raise ValueError(f"Expected a 2D window, got shape {window.shape}")
    values: list[float] = []
    for channel in range(window.shape[1]):
        values.extend(extract_channel_features(window[:, channel], config))
    return np.asarray(values, dtype=np.float32)


def extract_feature_matrix(windows: np.ndarray, config: FeatureConfig | None = None) -> np.ndarray:
    return np.vstack([extract_window_features(window, config) for window in windows]).astype(np.float32)

