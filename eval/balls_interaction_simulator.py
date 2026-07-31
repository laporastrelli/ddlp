"""Exact BALLS_INTERACTION physics/rendering adapter.

This module vendors the minimal dataset-generation physics simulator used by
G-SWM for the BALLS_INTERACTION dataset.  It intentionally implements the
generator transition and renderer, not the learned G-SWM model.

Source pinned locally at:
  /data2/users/lr4617/external/G-SWM
  commit 1423553c30e4340cbe2278639316941cfd16acb6
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import imageio.v2 as imageio
import numpy as np


DEFAULT_GSWM_ROOT = Path("/data2/users/lr4617/external/G-SWM")
DEFAULT_SHAPE_DIR = (
    DEFAULT_GSWM_ROOT / "scripts" / "dataset_balls" / "shapes"
)

SHAPE_LISTS = [
    "circle16",
    "star16",
    "cross16",
    "cross_rotate16",
    "diamond16",
]


def load_shape_images(shape_dir: str | Path = DEFAULT_SHAPE_DIR) -> list[np.ndarray]:
    """Load the original G-SWM binary shape templates."""
    shape_dir = Path(shape_dir)
    shapes = []
    for name in SHAPE_LISTS:
        path = shape_dir / f"{name}.png"
        if not path.is_file():
            raise FileNotFoundError(path)
        shapes.append(imageio.imread(path))
    return shapes


def is_overlapping(
    loc1: np.ndarray,
    loc2: np.ndarray,
    s1: float,
    s2: float,
    shape1: float,
    shape2: float,
    layer1: float,
    layer2: float,
    present1: float,
    present2: float,
) -> bool:
    """Mirror G-SWM's overlap predicate."""
    x1, y1 = loc1
    x2, y2 = loc2

    if present1 == 0 or present2 == 0:
        return False
    if layer1 != layer2:
        return False
    if shape1 == 0 and shape2 == 0:
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) < (s1 + s2) ** 2
    return not (
        x1 + s1 < x2 - s2
        or x2 + s2 < x1 - s1
        or y1 + s1 < y2 - s2
        or y2 + s2 < y1 - s1
    )


def update_speed(
    loc1: np.ndarray,
    loc2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    mass1: float,
    mass2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror G-SWM's elastic two-object velocity update."""
    w = loc1 - loc2
    norm = np.linalg.norm(w)
    if norm == 0:
        return v1, v2
    w = w / norm

    v1_mag = w.dot(v1)
    v2_mag = w.dot(v2)
    v1 = v1 + w * (2 * mass2 / (mass1 + mass2)) * (v2_mag - v1_mag)
    v2 = v2 + w * (2 * mass1 / (mass1 + mass2)) * (v1_mag - v2_mag)
    return v1, v2


def camera_canvas(
    canvas: np.ndarray,
    canvas_size: tuple[int, int],
    camera_size: tuple[int, int],
) -> np.ndarray:
    can_h, can_w = canvas_size
    cam_h, cam_w = camera_size
    return canvas[
        int(can_h / 2 - cam_h / 2) : int(can_h / 2 + cam_h / 2),
        int(can_w / 2 - cam_w / 2) : int(can_w / 2 + cam_w / 2),
    ]


def draw_shape(
    canvas: np.ndarray,
    position: tuple[float, float],
    size: float,
    shape: np.ndarray,
    color: np.ndarray,
) -> np.ndarray:
    """Mirror G-SWM's affine shape renderer."""
    height, width, _ = canvas.shape
    shape_h, shape_w, *_ = shape.shape
    shape_corners = np.float32([[0, 0], [0, shape_h], [shape_w, 0]])
    x_min = position[0] - size
    y_min = position[1] - size
    x_max = position[0] + size
    y_max = position[1] + size
    shape = 255 - shape
    shape_corners_transformed = np.float32(
        [[x_min, y_min], [x_min, y_max], [x_max, y_min]]
    )
    transform = cv2.getAffineTransform(
        shape_corners,
        shape_corners_transformed,
    )
    transformed = cv2.warpAffine(shape, transform, (width, height))
    transformed = transformed / 255.0
    return canvas * (1 - transformed) + color * transformed


def make_id(in_camera: np.ndarray) -> np.ndarray:
    """Mirror G-SWM's per-object visible-id assignment."""
    timesteps, num_objects = in_camera.shape
    id_count = 1
    prev_in_camera = np.zeros(num_objects)
    curr_ids = np.zeros(num_objects)
    ids = []
    for timestep in range(timesteps):
        curr_in_camera = in_camera[timestep]
        curr_ids[curr_in_camera == False] = 0
        indices_appear = (prev_in_camera == False) & (curr_in_camera == True)
        num_appear = indices_appear.sum()
        curr_ids[indices_appear] = id_count + np.arange(num_appear)
        ids.append(curr_ids.copy())
        id_count += num_appear
        prev_in_camera = curr_in_camera
    return np.stack(ids, axis=0)


def _time_major(
    values: np.ndarray | float | int,
    *,
    num_steps: int,
    num_objects: int,
    trailing_shape: tuple[int, ...] = (),
    name: str,
) -> np.ndarray:
    """Return values as [T,O,*trailing_shape], repeating static attrs."""
    values = np.asarray(values)
    target_shape = (num_objects,) + trailing_shape
    if values.shape == target_shape:
        return np.repeat(values[None], num_steps, axis=0)
    if values.shape == (num_steps,) + target_shape:
        return values.copy()
    if values.shape == (1,) + target_shape:
        return np.repeat(values, num_steps, axis=0)
    raise ValueError(
        f"{name} must have shape {target_shape}, "
        f"{(1,) + target_shape}, or {(num_steps,) + target_shape}; "
        f"got {values.shape}"
    )


def render_frames(
    *,
    positions: np.ndarray,
    shapes: np.ndarray,
    layers: np.ndarray,
    sizes: np.ndarray,
    colors: np.ndarray,
    present: np.ndarray,
    canvas_size: tuple[int, int] = (64, 64),
    camera_size: tuple[int, int] = (64, 64),
    round_position: bool = False,
    shape_images: Iterable[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render frames with the original G-SWM renderer.

    Args:
        positions: [T,O,2] in G-SWM pixel-space ``(x, y)`` coordinates.
        shapes/layers/sizes/present: [T,O].
        colors: [T,O,3] in [0,1].

    Returns:
        frames_uint8: [T,H,W,3].
        in_camera: [T,O].
        ids: [T,O].
    """
    positions = np.asarray(positions, dtype=np.float64)
    shapes = np.asarray(shapes)
    layers = np.asarray(layers)
    sizes = np.asarray(sizes)
    colors = np.asarray(colors)
    present = np.asarray(present)
    shape_images = list(shape_images or load_shape_images())

    timesteps, num_objects, _ = positions.shape
    in_camera = np.zeros((timesteps, num_objects))
    videos = []
    for timestep in range(timesteps):
        canvas = np.zeros(canvas_size + (3,))
        for layer in range(int(np.max(layers)) + 1):
            for obj_idx in range(num_objects):
                if present[timestep, obj_idx] == 1 and layers[timestep, obj_idx] == layer:
                    prev_canvas = canvas.copy()
                    if round_position:
                        x = int(np.around(positions[timestep, obj_idx, 1]))
                        y = int(np.around(positions[timestep, obj_idx, 0]))
                    else:
                        x, y = positions[timestep, obj_idx]
                    canvas = draw_shape(
                        canvas,
                        (x, y),
                        sizes[timestep, obj_idx],
                        shape_images[int(shapes[timestep, obj_idx])],
                        colors[timestep, obj_idx],
                    )

                    prev_frame = camera_canvas(
                        prev_canvas,
                        canvas_size,
                        camera_size,
                    )
                    curr_frame = camera_canvas(
                        canvas,
                        canvas_size,
                        camera_size,
                    )
                    in_camera[timestep, obj_idx] = not np.array_equal(
                        prev_frame,
                        curr_frame,
                    )

        frame = camera_canvas(canvas, canvas_size, camera_size)
        videos.append((frame * 255).astype(np.uint8))

    ids = make_id(in_camera)
    return np.stack(videos, axis=0), in_camera, ids


@dataclass
class BallsInteractionSimulator:
    """Restartable BALLS_INTERACTION physics simulator."""

    canvas_size: tuple[int, int] = (64, 64)
    camera_size: tuple[int, int] = (64, 64)
    updates_per_second: int = 10
    interaction: bool = True
    round_position: bool = False
    shape_dir: str | Path = DEFAULT_SHAPE_DIR

    def __post_init__(self) -> None:
        self.shape_images = load_shape_images(self.shape_dir)

    def simulate_from_state(
        self,
        positions_t: np.ndarray,
        velocities_t: np.ndarray,
        sizes: np.ndarray,
        masses: np.ndarray,
        colors: np.ndarray,
        shapes: np.ndarray,
        *,
        num_steps: int,
        layers: np.ndarray | None = None,
        present: np.ndarray | None = None,
        render: bool = True,
        return_events: bool = False,
    ) -> dict[str, np.ndarray]:
        """Simulate a rollout initialized from a dataset state.

        ``num_steps`` includes the initial state.  For example, starting from
        HDF5 timestep h and replaying h..99 uses ``num_steps = 100 - h``.
        """
        num_steps = int(num_steps)
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")

        positions_t = np.asarray(positions_t, dtype=np.float64)
        velocities_t = np.asarray(velocities_t, dtype=np.float64)
        if positions_t.ndim != 2 or positions_t.shape[-1] != 2:
            raise ValueError(
                f"positions_t must have shape [O,2], got {positions_t.shape}"
            )
        if velocities_t.shape != positions_t.shape:
            raise ValueError(
                "velocities_t must match positions_t shape; "
                f"got {velocities_t.shape} vs {positions_t.shape}"
            )
        num_objects = positions_t.shape[0]

        sizes = _time_major(
            sizes,
            num_steps=num_steps,
            num_objects=num_objects,
            name="sizes",
        ).astype(np.float64)
        masses = _time_major(
            masses,
            num_steps=num_steps,
            num_objects=num_objects,
            name="masses",
        ).astype(np.float64)
        colors = _time_major(
            colors,
            num_steps=num_steps,
            num_objects=num_objects,
            trailing_shape=(3,),
            name="colors",
        ).astype(np.float64)
        shapes = _time_major(
            shapes,
            num_steps=num_steps,
            num_objects=num_objects,
            name="shapes",
        )
        if layers is None:
            layers = np.zeros((num_objects,), dtype=np.float64)
        layers = _time_major(
            layers,
            num_steps=num_steps,
            num_objects=num_objects,
            name="layers",
        )
        if present is None:
            present = np.ones((num_objects,), dtype=np.float64)
        present = _time_major(
            present,
            num_steps=num_steps,
            num_objects=num_objects,
            name="present",
        )

        can_h, can_w = self.canvas_size
        bounds = np.repeat(
            np.array([can_w, can_h]).reshape((1, 2)),
            num_objects,
            axis=0,
        )
        eps = 1.0 / int(self.updates_per_second)

        positions = np.zeros((num_steps, num_objects, 2), dtype=np.float64)
        velocities = np.zeros_like(positions)
        wall_bounce_substeps = None
        object_collision_substeps = None
        if return_events:
            num_transitions = max(0, num_steps - 1)
            num_substeps = int(self.updates_per_second)
            wall_bounce_substeps = np.zeros(
                (num_transitions, num_substeps, num_objects, 2),
                dtype=bool,
            )
            object_collision_substeps = np.zeros(
                (num_transitions, num_substeps, num_objects, num_objects),
                dtype=bool,
            )
        x = positions_t.copy()
        v = velocities_t.copy()
        positions[0] = x
        velocities[0] = v

        for timestep in range(1, num_steps):
            transition_index = timestep - 1
            for substep in range(int(self.updates_per_second)):
                size_t = sizes[timestep, :, np.newaxis]

                x_attempt = x + eps * v
                indices = x_attempt - size_t < 0
                v_before = v.copy() if return_events else None
                v[indices] = np.abs(v[indices])
                if return_events:
                    wall_bounce_substeps[
                        transition_index,
                        substep,
                    ] |= indices & np.not_equal(v, v_before)

                indices = x_attempt + size_t > bounds
                v_before = v.copy() if return_events else None
                v[indices] = -1 * np.abs(v[indices])
                if return_events:
                    wall_bounce_substeps[
                        transition_index,
                        substep,
                    ] |= indices & np.not_equal(v, v_before)

                x_attempt = x + eps * v
                if self.interaction:
                    for i in range(num_objects):
                        for j in range(i):
                            if is_overlapping(
                                x_attempt[i],
                                x_attempt[j],
                                sizes[timestep, i],
                                sizes[timestep, j],
                                shapes[timestep, i],
                                shapes[timestep, j],
                                layers[timestep, i],
                                layers[timestep, j],
                                present[timestep, i],
                                present[timestep, j],
                            ):
                                v_i_before = v[i].copy()
                                v_j_before = v[j].copy()
                                v_i_after, v_j_after = update_speed(
                                    x_attempt[i],
                                    x_attempt[j],
                                    v_i_before,
                                    v_j_before,
                                    masses[timestep, i],
                                    masses[timestep, j],
                                )
                                v[i], v[j] = v_i_after, v_j_after
                                if return_events and (
                                    np.any(np.not_equal(v_i_after, v_i_before))
                                    or np.any(np.not_equal(v_j_after, v_j_before))
                                ):
                                    object_collision_substeps[
                                        transition_index,
                                        substep,
                                        i,
                                        j,
                                    ] = True
                                    object_collision_substeps[
                                        transition_index,
                                        substep,
                                        j,
                                        i,
                                    ] = True
                x = x + eps * v

            positions[timestep] = x.copy()
            velocities[timestep] = v.copy()

        output = {
            "positions": positions,
            "velocities": velocities,
            "sizes": sizes,
            "masses": masses,
            "colors": colors,
            "shapes": shapes,
            "layers": layers,
            "present": present,
        }
        if return_events:
            wall_bounce_by_transition = wall_bounce_substeps.any(axis=(1, 3))
            object_collision_by_transition = object_collision_substeps.any(
                axis=(1, 3)
            )
            output.update(
                {
                    "wall_bounce_substeps": wall_bounce_substeps,
                    "object_collision_substeps": object_collision_substeps,
                    "wall_bounce_by_transition": wall_bounce_by_transition,
                    "object_collision_by_transition": (
                        object_collision_by_transition
                    ),
                    "event_affected_by_transition": (
                        wall_bounce_by_transition
                        | object_collision_by_transition
                    ),
                }
            )
        if render:
            frames, in_camera, ids = render_frames(
                positions=positions,
                shapes=shapes,
                layers=layers,
                sizes=sizes,
                colors=colors,
                present=present,
                canvas_size=self.canvas_size,
                camera_size=self.camera_size,
                round_position=self.round_position,
                shape_images=self.shape_images,
            )
            output.update(
                {
                    "frames": frames,
                    "in_camera": in_camera,
                    "ids": ids,
                }
            )
        return output


def overlap_signature(
    positions: np.ndarray,
    sizes: np.ndarray,
    shapes: np.ndarray,
    layers: np.ndarray,
    present: np.ndarray,
) -> np.ndarray:
    """Return [T,num_pairs] binary object-overlap/contact signatures."""
    positions = np.asarray(positions)
    sizes = np.asarray(sizes)
    shapes = np.asarray(shapes)
    layers = np.asarray(layers)
    present = np.asarray(present)
    timesteps, num_objects, _ = positions.shape
    signatures = []
    for timestep in range(timesteps):
        pairs = []
        for i in range(num_objects):
            for j in range(i):
                pairs.append(
                    is_overlapping(
                        positions[timestep, i],
                        positions[timestep, j],
                        sizes[timestep, i],
                        sizes[timestep, j],
                        shapes[timestep, i],
                        shapes[timestep, j],
                        layers[timestep, i],
                        layers[timestep, j],
                        present[timestep, i],
                        present[timestep, j],
                    )
                )
        signatures.append(pairs)
    return np.asarray(signatures, dtype=bool)
