"""Shared definitions and metrics for residual-scaling diagnostics."""

from __future__ import annotations

import math

import numpy as np


DEFAULT_RESIDUAL_SCALES = (
    0.0,
    1.0 / 32.0,
    1.0 / 16.0,
    1.0 / 8.0,
    1.0 / 4.0,
    1.0 / 2.0,
    3.0 / 4.0,
    1.0,
)


def parse_residual_scales(value: str | None) -> list[float]:
    if value is None:
        return list(DEFAULT_RESIDUAL_SCALES)
    scales = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        scale = float(token)
        if not np.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError(
                f"Residual scales must be finite and in [0,1], got {token!r}"
            )
        scales.append(scale)
    if not scales:
        raise ValueError("At least one residual scale is required")
    if len(set(scales)) != len(scales):
        raise ValueError(f"Residual scales contain duplicates: {scales}")
    return sorted(scales)


def scale_token(scale: float) -> str:
    return f"{float(scale):.8f}".rstrip("0").rstrip(".").replace(".", "p")


def vector_mse_curves(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if values.shape != target.shape or values.shape[-1] != 2:
        raise ValueError(
            f"Expected matching [...,objects,2] arrays, got {values.shape} "
            f"and {target.shape}"
        )
    return np.mean(np.sum((values - target) ** 2, axis=-1), axis=-1)


def bootstrap_mean_interval(
    curves: np.ndarray,
    *,
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curves = np.asarray(curves, dtype=np.float64)
    if curves.ndim != 2 or curves.shape[0] == 0:
        raise ValueError(f"Expected nonempty [episodes,time] curves, got {curves.shape}")
    mean = np.nanmean(curves, axis=0)
    if int(samples) <= 0 or curves.shape[0] == 1:
        return mean, mean.copy(), mean.copy()
    rng = np.random.default_rng(int(seed))
    draws = np.empty((int(samples), curves.shape[1]), dtype=np.float64)
    for index in range(int(samples)):
        selected = rng.integers(0, curves.shape[0], size=curves.shape[0])
        draws[index] = np.nanmean(curves[selected], axis=0)
    tail = (1.0 - float(confidence)) / 2.0
    lower, upper = np.nanquantile(draws, [tail, 1.0 - tail], axis=0)
    return mean, lower, upper


def persistent_saturation_time(
    curve: np.ndarray,
    ceiling: np.ndarray | float,
    *,
    fraction: float = 0.9,
    persistence: int = 5,
) -> int:
    curve = np.asarray(curve, dtype=np.float64)
    ceiling = np.broadcast_to(np.asarray(ceiling, dtype=np.float64), curve.shape)
    reached = curve >= float(fraction) * ceiling
    width = max(1, int(persistence))
    if reached.size < width:
        return -1
    for start in range(reached.size - width + 1):
        if bool(reached[start : start + width].all()):
            return int(start)
    return -1


def local_log_scaling_exponent(
    scales: np.ndarray,
    mean_error: np.ndarray,
    *,
    eps: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    scales = np.asarray(scales, dtype=np.float64)
    error = np.asarray(mean_error, dtype=np.float64)
    positive = scales > 0.0
    scales = scales[positive]
    error = error[positive]
    if scales.size < 2 or error.shape[0] != scales.size:
        raise ValueError("At least two positive scales are required")
    log_scale = np.log(scales)
    exponent = np.diff(np.log(np.maximum(error, eps)), axis=0)
    exponent /= np.diff(log_scale)[:, None]
    centers = np.sqrt(scales[:-1] * scales[1:])
    return centers, exponent


def reduction_factor(scale: float) -> float:
    return math.inf if float(scale) == 0.0 else 1.0 / float(scale)
