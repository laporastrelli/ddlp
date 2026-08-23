#!/usr/bin/env python3
"""Generate the manifest-defined 2x4 A/B deterministic-AE warm-start matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path


CELLS = {
    "A_warmstart": "legacy",
    "B_warmstart": "free_collision",
}

G_ALIGNMENT_KEYS = {
    "adam_betas",
    "adam_eps",
    "animation_fps",
    "animation_horizon",
    "beta_dyn",
    "beta_dyn_rec",
    "beta_kl",
    "beta_rec",
    "cond_steps",
    "dataset_kwargs",
    "device",
    "dynamics_acceleration_bound_enabled",
    "dynamics_dt",
    "dynamics_environment_enabled",
    "dynamics_environment_grid_size",
    "dynamics_max_acceleration_px",
    "eval_epoch_freq",
    "eval_im_metrics",
    "image_metric_batch_size",
    "iou_thresh",
    "kl_balance",
    "lr",
    "num_epochs",
    "num_static_frames",
    "position_bound_loss_weight",
    "recon_loss_type",
    "scheduler_gamma",
    "stage2_clip_grad_norm",
    "stage2_num_epochs",
    "stage2_rollout_horizons",
    "timestep_horizon",
    "train_animation_horizon",
    "train_enc_prior",
    "validation_cond_steps",
    "validation_horizon",
    "warmup_epoch",
    "weight_decay",
}

CHECKPOINT_EXCLUSIONS = [
    "dyn_module.",
    "position_dyn_module.",
    "attribute_dyn_module.",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")


def validate_column(column: dict, manifest: dict, verify_hash: bool) -> tuple[dict, dict]:
    required = {
        "name",
        "dataset",
        "dataset_label",
        "dataset_root",
        "required_splits",
        "k",
        "n_kp_enc",
        "topk",
        "n_proposal_candidates",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_epoch",
        "ae_hparams",
        "source_revision",
        "source_diff_sha256",
        "historical_source",
    }
    missing = sorted(required - set(column))
    if missing:
        raise ValueError(f"manifest column is missing keys: {missing}")

    checkpoint = Path(column["checkpoint"])
    ae_hparams_path = Path(column["ae_hparams"])
    dataset_root = Path(column["dataset_root"])
    for path, label in (
        (checkpoint, "warm-start checkpoint"),
        (ae_hparams_path, "AE hparams"),
    ):
        if not path.is_absolute():
            raise ValueError(f"{label} path must be absolute: {path}")
        require_file(path, label)
    if not dataset_root.is_absolute():
        raise ValueError(f"dataset root must be absolute: {dataset_root}")
    for split in column["required_splits"]:
        require_file(dataset_root / f"{split}.hdf5", f"{split} split")

    if verify_hash:
        actual = sha256_file(checkpoint)
        if actual != column["checkpoint_sha256"]:
            raise ValueError(
                f"{column['name']} checkpoint SHA-256 mismatch: "
                f"{actual} != {column['checkpoint_sha256']}"
            )

    ae = load_json(ae_hparams_path)
    expected_ds = "balls" if column["dataset"] == "balls" else "stage2_balls"
    expected = {
        "ds": expected_ds,
        "n_kp_enc": int(column["n_kp_enc"]),
        "topk": int(column["topk"]),
        "n_proposal_candidates": int(column["n_proposal_candidates"]),
        "source_revision": column["source_revision"],
        "source_diff_sha256": column["source_diff_sha256"],
        "content_mode": "framewise_debug",
        "background_mode": "framewise_debug",
        "scale_mode": "proposal_local_head_framewise",
        "use_fixed_background": False,
        "learn_fixed_background": True,
        "learn_fixed_RGB_background": False,
    }
    mismatches = {
        key: (ae.get(key), value)
        for key, value in expected.items()
        if ae.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"{column['name']} AE hparams mismatch: {mismatches}"
        )

    g_path = Path(manifest["g_references"][column["dataset"]])
    if not g_path.is_absolute():
        raise ValueError(f"G reference must be absolute: {g_path}")
    require_file(g_path, "G reference")
    g_config_path = Path(
        manifest["g_config_references"][column["dataset"]]
    )
    if not g_config_path.is_absolute():
        raise ValueError(f"G config reference must be absolute: {g_config_path}")
    require_file(g_config_path, "G config reference")
    g_reference = load_json(g_path)
    return ae, g_reference


def generate(
    manifest_path: Path,
    *,
    config_root: Path | None = None,
    output_root: Path | None = None,
    seed: int = 0,
    verify_checkpoint_hashes: bool = True,
) -> Path:
    manifest_path = manifest_path.expanduser().resolve()
    manifest = load_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported warm-start manifest schema")
    columns = manifest.get("columns", [])
    if len(columns) != 4:
        raise ValueError(f"the 2x4 manifest must contain 4 columns, got {len(columns)}")
    names = [column.get("name") for column in columns]
    if len(set(names)) != 4:
        raise ValueError("manifest column names must be unique")

    config_root = (
        Path(manifest["config_root"])
        if config_root is None
        else Path(config_root)
    ).expanduser().resolve()
    output_root = (
        Path(manifest["output_root"])
        if output_root is None
        else Path(output_root)
    ).expanduser().resolve()
    expected_global_batch = int(manifest["effective_global_batch_size"])
    cell_resources = manifest.get("cell_resources", {})
    if set(cell_resources) != set(CELLS):
        raise ValueError("manifest must define resources for both matrix cells")
    for cell, resources in cell_resources.items():
        processes = int(resources["accelerate_num_processes"])
        per_process = int(resources["effective_per_process_batch_size"])
        accumulation = int(resources["gradient_accumulation_steps"])
        if (
            processes < 1
            or accumulation < 1
            or processes * per_process * accumulation
            != expected_global_batch
        ):
            raise ValueError(
                f"{cell} resource profile does not preserve global batch "
                f"{expected_global_batch}: {processes} x {per_process} "
                f"x {accumulation}"
            )
    if expected_global_batch != 32:
        raise ValueError("this matrix requires effective global batch 32")

    registry = {
        "schema_version": 1,
        "matrix_name": manifest["matrix_name"],
        "manifest": str(manifest_path),
        "config_root": str(config_root),
        "output_root": str(output_root),
        "cell_resources": deepcopy(cell_resources),
        "effective_global_batch_size": expected_global_batch,
        "runs": [],
    }

    for column in columns:
        ae, g_reference = validate_column(
            column, manifest, verify_checkpoint_hashes
        )
        config_base = deepcopy(ae)
        for key in G_ALIGNMENT_KEYS:
            if key in g_reference:
                config_base[key] = deepcopy(g_reference[key])

        config_base.pop("source_revision", None)
        config_base.pop("source_diff_sha256", None)
        config_base.pop("deterministic_ae_variant", None)
        config_base.update(
            {
                "ds": "balls" if column["dataset"] == "balls" else "stage2_balls",
                "dataset_label": column["dataset_label"],
                "root": column["dataset_root"],
                "seed": int(seed),
                "n_kp_enc": int(column["n_kp_enc"]),
                "topk": int(column["topk"]),
                "n_proposal_candidates": int(column["n_proposal_candidates"]),
                "batch_size": expected_global_batch,
                "accelerate_preserve_global_batch_size": True,
                "requested_global_batch_size": expected_global_batch,
                "effective_global_batch_size": expected_global_batch,
                "load_model": True,
                "pretrained_path": column["checkpoint"],
                "checkpoint_load_mode": "weights_only",
                "checkpoint_exclude_prefixes": CHECKPOINT_EXCLUSIONS,
                "ignore_incompatible_checkpoint_shapes": False,
                "reset_posterior_logvar_on_load": True,
                "deterministic_model": False,
                "posterior_stochastic_start_epoch": 0,
                "noisy_warmup_enabled": False,
                "sequence_encoder_mode": "tracking",
                "offset_warmup_epochs": 0,
                "offset_warmup_ramp_epochs": 0,
                "offset_warmup_force_framewise": False,
                "offset_warmup_force_framewise_during_ramp": False,
                "proposal_freeze_epoch": 0,
                "dynamics_mode": "scheduled",
                "start_dyn_epoch": 5,
                "warmup_epoch": 0,
                "beta_dyn_ramp_epochs": 0,
                "matrix_name": manifest["matrix_name"],
                "matrix_column": column["name"],
                "warmstart_checkpoint": column["checkpoint"],
                "warmstart_checkpoint_sha256": column["checkpoint_sha256"],
                "warmstart_checkpoint_epoch": int(column["checkpoint_epoch"]),
                "warmstart_ae_hparams": column["ae_hparams"],
                "warmstart_ae_hparams_sha256": sha256_file(
                    Path(column["ae_hparams"])
                ),
                "warmstart_source_revision": column["source_revision"],
                "warmstart_source_diff_sha256": column["source_diff_sha256"],
                "warmstart_historical_source": bool(
                    column["historical_source"]
                ),
                "g_alignment_reference": manifest["g_references"][
                    column["dataset"]
                ],
                "g_alignment_reference_sha256": sha256_file(
                    Path(manifest["g_references"][column["dataset"]])
                ),
                "g_config_reference": manifest["g_config_references"][
                    column["dataset"]
                ],
                "g_config_reference_sha256": sha256_file(
                    Path(
                        manifest["g_config_references"][column["dataset"]]
                    )
                ),
            }
        )

        if config_base["num_epochs"] != g_reference["num_epochs"]:
            raise AssertionError("G epoch alignment was not preserved")
        if config_base["dataset_kwargs"] != g_reference["dataset_kwargs"]:
            raise AssertionError("G dataset-window alignment was not preserved")

        for cell, prior in CELLS.items():
            config = deepcopy(config_base)
            resources = cell_resources[cell]
            stage1_dir = (
                output_root
                / column["dataset_label"]
                / column["name"]
                / cell
                / f"seed_{seed}"
                / "stage1"
            )
            stage2_dir = stage1_dir.parent / "stage2"
            config.update(
                {
                    "experiment_cell": cell,
                    "run_prefix": (
                        f"_{manifest['matrix_name']}_{column['name']}_"
                        f"{cell}_seed{seed}"
                    ),
                    "output_dir": str(stage1_dir),
                    "stage2_output_dir": str(stage2_dir),
                    "position_prior_type": prior,
                    "dynamics_prior_type": prior,
                    "resolved_position_prior_type": prior,
                    "attribute_prior_type": "all_native",
                    "accelerate_num_processes": int(
                        resources["accelerate_num_processes"]
                    ),
                    "effective_per_process_batch_size": int(
                        resources["effective_per_process_batch_size"]
                    ),
                    "gradient_accumulation_steps": int(
                        resources["gradient_accumulation_steps"]
                    ),
                }
            )
            config_path = (
                config_root
                / column["dataset_label"]
                / column["name"]
                / cell
                / f"seed_{seed}.json"
            )
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            registry["runs"].append(
                {
                    "column": column["name"],
                    "dataset": column["dataset"],
                    "dataset_label": column["dataset_label"],
                    "k": int(column["k"]),
                    "cell": cell,
                    "seed": int(seed),
                    "config": str(config_path),
                    "output_dir": str(stage1_dir),
                    "last_checkpoint": str(
                        stage1_dir / "saves" / "stage1_native_last.pth"
                    ),
                    "checkpoint": column["checkpoint"],
                    "checkpoint_sha256": column["checkpoint_sha256"],
                    "checkpoint_epoch": int(column["checkpoint_epoch"]),
                    "warmstart_source_revision": column["source_revision"],
                    "warmstart_source_diff_sha256": (
                        column["source_diff_sha256"]
                    ),
                    "accelerate_num_processes": int(
                        resources["accelerate_num_processes"]
                    ),
                    "effective_per_process_batch_size": int(
                        resources["effective_per_process_batch_size"]
                    ),
                    "gradient_accumulation_steps": int(
                        resources["gradient_accumulation_steps"]
                    ),
                    "effective_global_batch_size": expected_global_batch,
                }
            )

    if len(registry["runs"]) != 8:
        raise AssertionError("generator did not produce exactly eight runs")
    output_dirs = [run["output_dir"] for run in registry["runs"]]
    if len(set(output_dirs)) != 8:
        raise AssertionError("generated output directories are not unique")

    registry_path = config_root / "run_registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    return registry_path


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo / "experiments" / "ab_warmstart_2x4_manifest.json",
    )
    parser.add_argument("--config-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-checkpoint-hashes", action="store_true")
    args = parser.parse_args()
    registry = generate(
        args.manifest,
        config_root=args.config_root,
        output_root=args.output_root,
        seed=args.seed,
        verify_checkpoint_hashes=not args.skip_checkpoint_hashes,
    )
    print(registry)


if __name__ == "__main__":
    main()
