#!/usr/bin/env python3
"""Strictly validate the generated 2x4 A/B AE-warm-start matrix."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.generate_ab_warmstart_2x4_configs import (
    CELLS,
    CHECKPOINT_EXCLUSIONS,
    G_ALIGNMENT_KEYS,
    load_json,
)
from utils.distributed_batch import resolve_distributed_batch
from utils.stage1_schedule import resolve_stage1_epoch_state


PAIR_IDENTITY_KEYS = {
    "accelerate_num_processes",
    "dynamics_prior_type",
    "experiment_cell",
    "gradient_accumulation_steps",
    "output_dir",
    "position_prior_type",
    "resolved_position_prior_type",
    "run_prefix",
    "stage2_output_dir",
}

COMMON_WARMSTART = {
    "load_model": True,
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
    "attribute_prior_type": "all_native",
    "batch_size": 32,
    "accelerate_preserve_global_batch_size": True,
    "requested_global_batch_size": 32,
    "effective_global_batch_size": 32,
    "n_proposal_candidates": 16,
    "content_mode": "framewise_debug",
    "background_mode": "framewise_debug",
    "scale_mode": "proposal_local_head_framewise",
    "use_fixed_background": False,
    "learn_fixed_background": True,
    "learn_fixed_RGB_background": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def different_keys(left: dict, right: dict) -> set[str]:
    return {
        key
        for key in set(left) | set(right)
        if left.get(key) != right.get(key)
    }


def require_values(config: dict, expected: dict, label: str) -> None:
    mismatches = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{label} contract mismatch: {mismatches}")


def validate_dataset(column: dict, config: dict) -> None:
    import h5py

    root = Path(column["dataset_root"])
    if Path(config["root"]) != root:
        raise ValueError(
            f"{column['name']} dataset root mismatch: {config['root']} != {root}"
        )
    required_frames = int(config["timestep_horizon"]) + 1
    for split in column["required_splits"]:
        path = root / f"{split}.hdf5"
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as h5:
            if "imgs" not in h5:
                raise ValueError(f"{path} has no imgs dataset")
            if int(h5["imgs"].shape[1]) < required_frames:
                raise ValueError(
                    f"{path} has fewer than {required_frames} frames"
                )


def validate_schedule(config: dict, label: str) -> None:
    states = {
        epoch: resolve_stage1_epoch_state(
            config,
            epoch,
            sequence_length=int(config["timestep_horizon"]) + 1,
        )
        for epoch in (0, 4, 5)
    }
    for epoch in (0, 4):
        state = states[epoch]
        if not state.use_tracking_encoder or state.run_dynamics:
            raise ValueError(
                f"{label} epoch {epoch} must track without dynamics: {state}"
            )
        if state.beta_dyn != 0.0 or state.offset_scale != 1.0:
            raise ValueError(f"{label} epoch {epoch} schedule mismatch: {state}")
        if state.deterministic or state.noisy or state.warmup_active:
            raise ValueError(f"{label} epoch {epoch} stochastic mismatch: {state}")
    epoch_5 = states[5]
    if not epoch_5.use_tracking_encoder or not epoch_5.run_dynamics:
        raise ValueError(f"{label} epoch 5 dynamics mismatch: {epoch_5}")
    if epoch_5.beta_dyn != float(config["beta_dyn"]):
        raise ValueError(f"{label} epoch 5 beta mismatch: {epoch_5}")
    if not all(state.proposal_freeze_active for state in states.values()):
        raise ValueError(f"{label} proposal freeze must be active from epoch 0")


def validate_g_alignment(config: dict, g: dict, label: str) -> None:
    expected = {
        key: g[key]
        for key in G_ALIGNMENT_KEYS
        if key in g
    }
    require_values(config, expected, f"{label} G alignment")
    processes = int(config["accelerate_num_processes"])
    resolved = resolve_distributed_batch(config, processes)
    if (
        resolved.requested_global,
        resolved.per_process,
        resolved.effective_global,
    ) != (
        32,
        int(config["effective_per_process_batch_size"]),
        32,
    ):
        raise ValueError(f"{label} global batch mismatch: {resolved}")


def effective_checkpoint_state(state_dict, model, exclusions):
    if getattr(model, "uses_factorized_position_prior", False):
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("dyn_module.")
        }
    return {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(tuple(exclusions))
    }


def model_schema(model):
    return tuple(
        (key, tuple(value.shape), str(value.dtype))
        for key, value in model.state_dict().items()
    )


def audit_checkpoint_column(
    column: dict,
    pair: dict[str, dict],
) -> list[dict]:
    import torch

    from train_ddlp import build_model_from_config as build_native
    from train_ddlp_accelerate import (
        build_model_from_config as build_accelerate,
    )
    from utils.checkpoint_loading import (
        classify_weights_only_compatibility,
        filter_checkpoint_state_dict_for_weights_only,
    )

    checkpoint_path = Path(column["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{checkpoint_path} is not a checkpoint dictionary")
    if int(checkpoint.get("epoch", -1)) != int(column["checkpoint_epoch"]):
        raise ValueError(
            f"{column['name']} checkpoint epoch mismatch: "
            f"{checkpoint.get('epoch')} != {column['checkpoint_epoch']}"
        )
    if checkpoint.get("training_stage") != "native_ddlp":
        raise ValueError(f"{column['name']} is not a native Stage-1 checkpoint")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"{column['name']} has no model_state_dict")

    ae_config = load_json(Path(column["ae_hparams"]))
    ae_model = build_native(ae_config)
    ae_model.load_state_dict(state_dict, strict=True)
    del ae_model
    gc.collect()

    reports = []
    for cell, config in pair.items():
        torch.manual_seed(913)
        native_model = build_native(config)
        native_schema = model_schema(native_model)
        exclusions = tuple(config["checkpoint_exclude_prefixes"])
        effective_source = effective_checkpoint_state(
            state_dict, native_model, exclusions
        )
        target_state = native_model.state_dict()
        source_only = sorted(set(effective_source) - set(target_state))
        shape_mismatches = [
            {
                "key": key,
                "checkpoint_shape": tuple(value.shape),
                "model_shape": tuple(target_state[key].shape),
            }
            for key, value in effective_source.items()
            if key in target_state
            and tuple(value.shape) != tuple(target_state[key].shape)
        ]
        if source_only or shape_mismatches:
            raise ValueError(
                f"{column['name']} {cell} checkpoint incompatibility: "
                f"source_only={source_only}, shape={shape_mismatches}"
            )

        filtered, filter_shape_skips, filter_target_skips = (
            filter_checkpoint_state_dict_for_weights_only(
                state_dict,
                native_model,
                ignore_shape_mismatch=True,
                exclude_prefixes=exclusions,
            )
        )
        if filter_shape_skips or filter_target_skips:
            raise ValueError(
                f"{column['name']} {cell} filtering skipped tensors: "
                f"shape={filter_shape_skips}, target={filter_target_skips}"
            )
        incompatible = native_model.load_state_dict(filtered, strict=False)
        compatibility = classify_weights_only_compatibility(
            incompatible,
            allowed_missing_prefixes=exclusions,
        )
        if not compatibility.compatible:
            raise ValueError(
                f"{column['name']} {cell} unexpected missing/unexpected keys: "
                f"{compatibility}"
            )
        non_dynamics_missing = [
            key
            for key in compatibility.missing_keys
            if not key.startswith(tuple(exclusions))
        ]
        if non_dynamics_missing:
            raise ValueError(
                f"{column['name']} {cell} has missing non-dynamics tensors: "
                f"{non_dynamics_missing}"
            )
        del native_model
        gc.collect()

        torch.manual_seed(913)
        accelerate_model = build_accelerate(config)
        accelerate_schema = model_schema(accelerate_model)
        if native_schema != accelerate_schema:
            raise ValueError(
                f"{column['name']} {cell} native/Accelerate schema mismatch"
            )
        del accelerate_model
        gc.collect()
        reports.append(
            {
                "column": column["name"],
                "cell": cell,
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "checkpoint_tensors": len(state_dict),
                "loaded_tensors": len(filtered),
                "shape_mismatches": 0,
                "source_only_tensors": 0,
                "missing_non_dynamics_tensors": 0,
                "native_accelerate_schema_match": True,
            }
        )
    del checkpoint, state_dict
    gc.collect()
    return reports


def validate(
    manifest_path: Path,
    registry_path: Path,
    *,
    verify_checkpoint_hashes: bool = True,
    audit_checkpoint_tensors: bool = True,
    report_path: Path | None = None,
) -> dict:
    manifest = load_json(manifest_path)
    registry = load_json(registry_path)
    columns = manifest.get("columns", [])
    runs = registry.get("runs", [])
    if len(columns) != 4 or len(runs) != 8:
        raise ValueError("matrix must contain exactly four columns and eight runs")
    if registry.get("manifest") != str(manifest_path.resolve()):
        raise ValueError("registry does not point to the selected manifest")

    run_keys = [
        (run["column"], run["cell"], int(run["seed"]))
        for run in runs
    ]
    if len(set(run_keys)) != 8:
        raise ValueError("registry run identities are not unique")
    output_dirs = [run["output_dir"] for run in runs]
    if len(set(output_dirs)) != 8:
        raise ValueError("registry output directories are not unique")

    reports = []
    run_by_key = {(run["column"], run["cell"]): run for run in runs}
    for column in columns:
        checkpoint_path = Path(column["checkpoint"])
        hparams_path = Path(column["ae_hparams"])
        for path in (checkpoint_path, hparams_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if verify_checkpoint_hashes:
            digest = sha256_file(checkpoint_path)
            if digest != column["checkpoint_sha256"]:
                raise ValueError(
                    f"{column['name']} checkpoint SHA mismatch: {digest}"
                )

        ae = load_json(hparams_path)
        require_values(
            ae,
            {
                "n_kp_enc": int(column["n_kp_enc"]),
                "topk": int(column["topk"]),
                "n_proposal_candidates": 16,
                "source_revision": column["source_revision"],
                "source_diff_sha256": column["source_diff_sha256"],
            },
            f"{column['name']} AE provenance",
        )
        g = load_json(Path(manifest["g_references"][column["dataset"]]))
        pair = {}
        for cell, prior in CELLS.items():
            run = run_by_key.get((column["name"], cell))
            if run is None:
                raise ValueError(f"missing run {column['name']} {cell}")
            config_path = Path(run["config"])
            if not config_path.is_file():
                raise FileNotFoundError(config_path)
            config = load_json(config_path)
            pair[cell] = config
            require_values(config, COMMON_WARMSTART, f"{column['name']} {cell}")
            resources = manifest["cell_resources"][cell]
            require_values(
                config,
                {
                    "matrix_name": manifest["matrix_name"],
                    "matrix_column": column["name"],
                    "n_kp_enc": int(column["n_kp_enc"]),
                    "topk": int(column["topk"]),
                    "pretrained_path": column["checkpoint"],
                    "warmstart_checkpoint": column["checkpoint"],
                    "warmstart_checkpoint_sha256": (
                        column["checkpoint_sha256"]
                    ),
                    "warmstart_checkpoint_epoch": int(
                        column["checkpoint_epoch"]
                    ),
                    "warmstart_ae_hparams": column["ae_hparams"],
                    "warmstart_source_revision": column["source_revision"],
                    "warmstart_source_diff_sha256": (
                        column["source_diff_sha256"]
                    ),
                    "warmstart_historical_source": bool(
                        column["historical_source"]
                    ),
                    "g_config_reference": manifest[
                        "g_config_references"
                    ][column["dataset"]],
                    "position_prior_type": prior,
                    "dynamics_prior_type": prior,
                    "resolved_position_prior_type": prior,
                    "accelerate_num_processes": int(
                        resources["accelerate_num_processes"]
                    ),
                    "effective_per_process_batch_size": int(
                        resources["effective_per_process_batch_size"]
                    ),
                    "gradient_accumulation_steps": int(
                        resources["gradient_accumulation_steps"]
                    ),
                },
                f"{column['name']} {cell}",
            )
            for key in (
                "root",
                "pretrained_path",
                "warmstart_checkpoint",
                "warmstart_ae_hparams",
                "g_alignment_reference",
                "g_config_reference",
                "output_dir",
                "stage2_output_dir",
            ):
                value = str(config[key])
                if not value.startswith("/vol/bitbucket/lr4617/"):
                    raise ValueError(
                        f"{column['name']} {cell} has non-GPU path "
                        f"{key}={value}"
                    )
                if "/data2/" in value:
                    raise ValueError(
                        f"{column['name']} {cell} retained a corgi path: {value}"
                    )
            if Path(config["output_dir"]) != Path(run["output_dir"]):
                raise ValueError(f"{column['name']} {cell} registry mismatch")
            validate_dataset(column, config)
            validate_schedule(config, f"{column['name']} {cell}")
            validate_g_alignment(config, g, f"{column['name']} {cell}")

        differences = different_keys(
            pair["A_warmstart"], pair["B_warmstart"]
        )
        if differences != PAIR_IDENTITY_KEYS:
            raise ValueError(
                f"{column['name']} A/B differences are not controlled: "
                f"actual={sorted(differences)}, "
                f"expected={sorted(PAIR_IDENTITY_KEYS)}"
            )
        if (
            pair["A_warmstart"]["pretrained_path"]
            != pair["B_warmstart"]["pretrained_path"]
        ):
            raise ValueError(f"{column['name']} A/B checkpoint mismatch")

        if audit_checkpoint_tensors:
            reports.extend(audit_checkpoint_column(column, pair))

    result = {
        "status": "passed",
        "matrix_name": manifest["matrix_name"],
        "columns": len(columns),
        "configs": len(runs),
        "checkpoint_hashes_verified": bool(verify_checkpoint_hashes),
        "checkpoint_tensor_audits": len(reports),
        "runs": reports,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo / "experiments" / "ab_warmstart_2x4_manifest.json",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=(
            repo
            / "configs"
            / "experiments"
            / "matrix_ab_ae_warmstart_2x4"
            / "run_registry.json"
        ),
    )
    parser.add_argument("--skip-checkpoint-hashes", action="store_true")
    parser.add_argument("--skip-checkpoint-tensors", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    registry_path = args.registry.expanduser().resolve()
    report_path = (
        args.report.expanduser().resolve()
        if args.report is not None
        else registry_path.parent / "validation_report.json"
    )
    result = validate(
        manifest_path,
        registry_path,
        verify_checkpoint_hashes=not args.skip_checkpoint_hashes,
        audit_checkpoint_tensors=not args.skip_checkpoint_tensors,
        report_path=report_path,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
