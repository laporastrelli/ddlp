"""Contracts shared by the scratch joint-tracking AE experiments."""

from __future__ import annotations

from dataclasses import dataclass

try:
    from experiments.attribute_temporality_ae_profiles import AEProfile
except ModuleNotFoundError:
    from attribute_temporality_ae_profiles import AEProfile


@dataclass(frozen=True)
class ProposalContextSpec:
    num_frames: int
    stride: int
    max_frame: int

    @property
    def indices(self) -> list[int]:
        return list(range(0, self.max_frame + 1, self.stride))[
            : self.num_frames
        ]


def normalize_joint_tracking_cell(value: str) -> str:
    cell = str(value).strip().upper()
    if cell not in {"J0", "J1"}:
        raise ValueError("joint-tracking cell must be J0 or J1")
    return cell


def proposal_context_spec(profile: AEProfile) -> ProposalContextSpec:
    num_frames = min(5, int(profile.num_static_frames))
    stride = max(1, int(profile.num_static_frames) // num_frames)
    max_frame = int(profile.num_static_frames) - 1
    spec = ProposalContextSpec(
        num_frames=num_frames,
        stride=stride,
        max_frame=max_frame,
    )
    if max(spec.indices) >= int(profile.num_static_frames):
        raise ValueError("proposal context must remain inside the burn-in")
    return spec


def joint_tracking_variant(profile: AEProfile, cell: str) -> str:
    cell = normalize_joint_tracking_cell(cell)
    context = "first_frame" if cell == "J0" else "burnin_strided"
    return (
        f"ae_k{profile.n_kp_enc}_{cell.lower()}_joint_tracking_"
        f"{context}_framewise"
    )
