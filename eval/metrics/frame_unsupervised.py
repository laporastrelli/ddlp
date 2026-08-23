"""Target-free visual degradation metrics for generated rollout frames."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

try:
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover - optional dependency path
    _ndimage = None


def _foreground_mask(
    frames,
    threshold,
    *,
    background_mode="border_median",
    cond_steps=None,
):
    """Detect foreground relative to a border or conditioning reference."""
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim != 5:
        raise ValueError(f"expected frames [E,T,C,H,W], got {x.shape}")
    if background_mode == "border_median":
        border = np.concatenate(
            [
                x[..., 0, :],
                x[..., -1, :],
                x[..., :, 0],
                x[..., :, -1],
            ],
            axis=-1,
        )
        background = np.median(border, axis=-1)[..., None, None]
    elif background_mode == "conditioning_median":
        if cond_steps is None:
            raise ValueError(
                "conditioning_median background requires cond_steps"
            )
        window = max(1, min(int(cond_steps), int(x.shape[1])))
        background = np.median(
            x[:, :window],
            axis=1,
            keepdims=True,
        )
    else:
        raise ValueError(
            "background_mode must be border_median or conditioning_median; "
            f"got {background_mode!r}"
        )
    diff = np.sqrt(((x - background) ** 2).sum(axis=2))
    return diff > float(threshold), diff


def _edge_energy(frames):
    gray = np.asarray(frames, dtype=np.float32).mean(axis=2)
    dx = np.abs(np.diff(gray, axis=-1))
    dy = np.abs(np.diff(gray, axis=-2))
    return 0.5 * (
        dx.mean(axis=(-1, -2)) + dy.mean(axis=(-1, -2))
    )


def _safe_ratio(num, denom, eps=1.0e-8):
    return np.asarray(num, dtype=np.float64) / (np.asarray(denom, dtype=np.float64) + eps)


def _fallback_components(mask):
    """Small connected-component fallback for 64x64 masks."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    areas = []
    boxes = []
    for y0 in range(h):
        for x0 in range(w):
            if not mask[y0, x0] or seen[y0, x0]:
                continue
            stack = [(y0, x0)]
            seen[y0, x0] = True
            area = 0
            y_min = y_max = y0
            x_min = x_max = x0
            while stack:
                y, x = stack.pop()
                area += 1
                y_min = min(y_min, y)
                y_max = max(y_max, y)
                x_min = min(x_min, x)
                x_max = max(x_max, x)
                for yy in (y - 1, y, y + 1):
                    for xx in (x - 1, x, x + 1):
                        if yy == y and xx == x:
                            continue
                        if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                            seen[yy, xx] = True
                            stack.append((yy, xx))
            areas.append(area)
            boxes.append((y_min, y_max + 1, x_min, x_max + 1))
    return np.asarray(areas, dtype=np.float32), boxes


def _component_stats(mask, min_area):
    if _ndimage is not None:
        labels, count = _ndimage.label(mask)
        if count == 0:
            return 0, 0, math.nan, math.nan, math.nan, 0
        areas = np.bincount(labels.ravel())[1:].astype(np.float32)
        boxes = _ndimage.find_objects(labels)
    else:
        areas, boxes = _fallback_components(mask)
        count = int(len(areas))
        if count == 0:
            return 0, 0, math.nan, math.nan, math.nan, 0

    visible = areas >= float(min_area)
    visible_areas = areas[visible]
    visible_count = int(visible.sum())
    small_fragment_count = int((areas < float(min_area)).sum())
    if visible_count == 0:
        return int(count), 0, math.nan, math.nan, math.nan, small_fragment_count

    aspects = []
    for keep, box in zip(visible, boxes):
        if not keep or box is None:
            continue
        if _ndimage is not None:
            y_slice, x_slice = box
            height = max(1, y_slice.stop - y_slice.start)
            width = max(1, x_slice.stop - x_slice.start)
        else:
            y_min, y_max, x_min, x_max = box
            height = max(1, y_max - y_min)
            width = max(1, x_max - x_min)
        aspects.append(max(width / height, height / width))
    aspects = np.asarray(aspects, dtype=np.float32)
    area_cv = float(visible_areas.std() / (visible_areas.mean() + 1.0e-8))
    return (
        int(count),
        visible_count,
        float(visible_areas.max()),
        float(visible_areas.mean()),
        float(aspects.mean()) if aspects.size else math.nan,
        small_fragment_count,
        area_cv,
    )


def _compute_frame_metric_arrays(
    frames,
    *,
    n_expected_objects=3,
    background_threshold=0.12,
    min_component_area=12.0,
    compute_components=True,
    background_mode="border_median",
    cond_steps=None,
):
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim != 5:
        raise ValueError(f"expected frames [E,T,C,H,W], got {x.shape}")
    episodes, horizon = int(x.shape[0]), int(x.shape[1])
    metrics = {}

    mask, diff = _foreground_mask(
        x,
        background_threshold,
        background_mode=background_mode,
        cond_steps=cond_steps,
    )
    area = mask.sum(axis=(-1, -2)).astype(np.float32)
    metrics["foreground_area_px"] = area
    metrics["foreground_fraction"] = area / float(x.shape[-1] * x.shape[-2])
    metrics["foreground_contrast"] = np.where(
        area > 0,
        (diff * mask).sum(axis=(-1, -2)) / np.maximum(area, 1.0),
        np.nan,
    )
    metrics["mean_luminance"] = x.mean(axis=(2, 3, 4))
    metrics["luminance_std"] = x.mean(axis=2).std(axis=(2, 3))
    metrics["edge_energy"] = _edge_energy(x)

    if not compute_components:
        return metrics

    component_count = np.zeros((episodes, horizon), dtype=np.float32)
    visible_count = np.zeros_like(component_count)
    largest_area = np.full_like(component_count, np.nan)
    mean_area = np.full_like(component_count, np.nan)
    mean_aspect = np.full_like(component_count, np.nan)
    small_fragments = np.zeros_like(component_count)
    area_cv = np.full_like(component_count, np.nan)
    for e in range(episodes):
        for t in range(horizon):
            stats = _component_stats(mask[e, t], min_component_area)
            if len(stats) == 6:
                count, visible, largest, mean, aspect, small = stats
                cv = math.nan
            else:
                count, visible, largest, mean, aspect, small, cv = stats
            component_count[e, t] = count
            visible_count[e, t] = visible
            largest_area[e, t] = largest
            mean_area[e, t] = mean
            mean_aspect[e, t] = aspect
            small_fragments[e, t] = small
            area_cv[e, t] = cv

    expected = float(n_expected_objects)
    metrics["component_count"] = component_count
    metrics["visible_component_count"] = visible_count
    metrics["component_count_error"] = np.abs(visible_count - expected)
    metrics["missing_component_rate"] = visible_count < expected
    metrics["extra_component_rate"] = visible_count > expected
    metrics["largest_component_area_px"] = largest_area
    metrics["mean_component_area_px"] = mean_area
    metrics["mean_component_aspect_ratio"] = mean_aspect
    metrics["small_fragment_count"] = small_fragments
    metrics["component_area_cv"] = area_cv
    return metrics


def compute_unsupervised_frame_episode_diagnostics(
    frames,
    *,
    cond_steps,
    n_expected_objects=3,
    background_threshold=0.12,
    min_component_area=12.0,
    compute_components=True,
    background_mode="border_median",
    episode_indices=None,
    late_start=None,
    late_end=None,
):
    """Summarize target-free visual diagnostics separately for each episode."""
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim != 5:
        raise ValueError(f"expected frames [E,T,C,H,W], got {x.shape}")
    metrics = _compute_frame_metric_arrays(
        x,
        n_expected_objects=n_expected_objects,
        background_threshold=background_threshold,
        min_component_area=min_component_area,
        compute_components=compute_components,
        background_mode=background_mode,
        cond_steps=cond_steps,
    )
    return summarize_frame_metric_arrays_by_episode(
        metrics,
        horizon=int(x.shape[1]),
        cond_steps=cond_steps,
        episode_indices=episode_indices,
        late_start=late_start,
        late_end=late_end,
    )


def summarize_frame_metric_arrays_by_episode(
    metrics,
    *,
    horizon,
    cond_steps,
    episode_indices=None,
    late_start=None,
    late_end=None,
):
    """Summarize already-computed visual metric arrays by episode."""
    first = next(iter(metrics.values()), None)
    if first is None:
        return []
    first = np.asarray(first)
    episodes = int(first.shape[0])
    horizon = int(horizon)
    cond_steps = int(cond_steps)
    pred_start = max(0, min(cond_steps, horizon - 1))
    late_start = horizon // 2 if late_start is None else int(late_start)
    late_start = max(pred_start, min(late_start, horizon - 1))
    late_end = horizon if late_end is None else int(late_end)
    late_end = max(late_start + 1, min(late_end, horizon))
    postcond_index = min(cond_steps, horizon - 1)

    if episode_indices is None:
        episode_indices = np.arange(episodes, dtype=np.int64)
    episode_indices = np.asarray(episode_indices, dtype=np.int64)
    if episode_indices.shape[0] != episodes:
        raise ValueError(
            f"episode_indices must have length {episodes}, got {episode_indices.shape}"
        )

    rows = []
    for e in range(episodes):
        row = {
            "episode_index": int(episode_indices[e]),
            "frame_late_start": int(late_start),
            "frame_late_end": int(late_end),
        }
        for name, values in sorted(metrics.items()):
            values = np.asarray(values)
            if values.shape[0] != episodes or values.shape[1] != horizon:
                raise ValueError(
                    f"metric {name!r} has shape {values.shape}; expected [{episodes},{horizon}]"
                )
            series = np.asarray(values[e], dtype=np.float64)
            pred = series[pred_start:]
            late = series[late_start:late_end]
            row[f"frame_{name}_mean_prediction"] = (
                float(np.nanmean(pred)) if pred.size and np.isfinite(pred).any() else math.nan
            )
            row[f"frame_{name}_mean_late"] = (
                float(np.nanmean(late)) if late.size and np.isfinite(late).any() else math.nan
            )
            row[f"frame_{name}_postcond"] = float(series[postcond_index])
            row[f"frame_{name}_final"] = float(series[-1])
            row[f"frame_{name}_final_over_postcond"] = float(
                _safe_ratio(series[-1], series[postcond_index])
            )
        rows.append(row)
    return rows


class UnsupervisedFrameMetricsAccumulator:
    """Streaming reducer for frame-intrinsic visual diagnostics."""

    def __init__(
        self,
        *,
        horizon,
        cond_steps,
        n_expected_objects=3,
        background_threshold=0.12,
        min_component_area=12.0,
        compute_components=True,
        background_mode="border_median",
    ):
        self.horizon = int(horizon)
        self.cond_steps = int(cond_steps)
        self.n_expected_objects = int(n_expected_objects)
        self.background_threshold = float(background_threshold)
        self.min_component_area = float(min_component_area)
        self.compute_components = bool(compute_components)
        self.background_mode = str(background_mode)
        self._sum = defaultdict(lambda: np.zeros(self.horizon, dtype=np.float64))
        self._count = defaultdict(lambda: np.zeros(self.horizon, dtype=np.float64))
        self._episodes = 0

    def _add(self, name, values):
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape[-1] != self.horizon:
            raise ValueError(f"{name} has wrong horizon: {arr.shape} vs {self.horizon}")
        finite = np.isfinite(arr)
        self._sum[name] += np.where(finite, arr, 0.0).sum(axis=0)
        self._count[name] += finite.sum(axis=0)

    def update(self, frames):
        x = np.asarray(frames, dtype=np.float32)
        if x.ndim != 5 or x.shape[1] != self.horizon:
            raise ValueError(f"expected frames [E,{self.horizon},C,H,W], got {x.shape}")
        episodes = int(x.shape[0])
        self._episodes += episodes

        metrics = _compute_frame_metric_arrays(
            x,
            n_expected_objects=self.n_expected_objects,
            background_threshold=self.background_threshold,
            min_component_area=self.min_component_area,
            compute_components=self.compute_components,
            background_mode=self.background_mode,
            cond_steps=self.cond_steps,
        )
        for name, values in metrics.items():
            self._add(name, values)
        return metrics

    def finalize(self):
        rows = []
        names = sorted(self._sum)
        for t in range(self.horizon):
            row = {
                "timestep": int(t),
                "phase": "conditioning" if t < self.cond_steps else "prediction",
            }
            for name in names:
                count = self._count[name][t]
                row[name] = (
                    float(self._sum[name][t] / count)
                    if count > 0
                    else math.nan
                )
            rows.append(row)

        pred_mask = np.arange(self.horizon) >= self.cond_steps
        summary = {
            "background_threshold": self.background_threshold,
            "background_mode": self.background_mode,
            "min_component_area": self.min_component_area,
            "component_metrics_enabled": self.compute_components,
            "num_episodes": int(self._episodes),
        }
        for name in names:
            values = np.asarray([row[name] for row in rows], dtype=np.float64)
            summary[f"{name}_mean_all"] = float(np.nanmean(values))
            summary[f"{name}_mean_prediction"] = (
                float(np.nanmean(values[pred_mask])) if pred_mask.any() else math.nan
            )
            summary[f"{name}_final"] = float(values[-1])
            if self.horizon >= 2:
                ref = values[min(self.cond_steps, self.horizon - 1)]
                summary[f"{name}_final_over_postcond"] = float(
                    values[-1] / (ref + 1.0e-8)
                )
        return rows, summary
