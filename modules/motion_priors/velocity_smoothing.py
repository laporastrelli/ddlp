"""Causal velocity smoothers for factorized motion priors.

The smoothers operate on object-wise velocity histories in pixel space:

    raw_velocity_px: [B, T, K, 2]

They deliberately smooth per slot rather than per pair.  Pairwise relative
velocities are then formed afterwards as ``v_j - v_i`` by the motion prior.
This keeps memory linear in the number of slots during smoothing.
"""

import math

import torch
import torch.nn as nn

from .base import finite_difference_velocity


class IdentityVelocitySmoother(nn.Module):
    """Legacy behavior: use backward finite-difference velocity unchanged."""

    def forward(self, position_px, raw_velocity_px=None):
        if raw_velocity_px is None:
            raw_velocity_px = finite_difference_velocity(position_px)
        diagnostics = {
            "raw_velocity_px": raw_velocity_px,
            "smoothed_velocity_px": raw_velocity_px,
            "velocity_smoother_delta_px": torch.zeros_like(raw_velocity_px),
        }
        return raw_velocity_px, diagnostics


class FIRVelocitySmoother(nn.Module):
    """Simple causal moving-average smoother.

    This is intentionally small and deterministic; it is useful as a cheap
    baseline against the learned S4D smoother.
    """

    def __init__(self, window=3):
        super().__init__()
        self.window = int(window)
        if self.window < 1:
            raise ValueError("FIR velocity smoother window must be >= 1")

    def forward(self, position_px, raw_velocity_px=None):
        if raw_velocity_px is None:
            raw_velocity_px = finite_difference_velocity(position_px)
        time = raw_velocity_px.shape[1]
        if self.window == 1 or time == 1:
            smoothed = raw_velocity_px
        else:
            chunks = []
            for index in range(time):
                start = max(0, index + 1 - self.window)
                chunks.append(
                    raw_velocity_px[:, start : index + 1].mean(
                        dim=1, keepdim=True
                    )
                )
            smoothed = torch.cat(chunks, dim=1)
        diagnostics = {
            "raw_velocity_px": raw_velocity_px,
            "smoothed_velocity_px": smoothed,
            "velocity_smoother_delta_px": smoothed - raw_velocity_px,
        }
        return smoothed, diagnostics


class S4DKernel(nn.Module):
    """Minimal diagonal S4 convolution kernel.

    This is adapted as a local, dependency-light S4D-style layer so the DDLP
    environment does not need the full state-spaces training stack, CUDA
    extensions, or PyTorch Lightning.
    """

    def __init__(
        self,
        d_model,
        d_state=64,
        dt_min=0.001,
        dt_max=0.1,
    ):
        super().__init__()
        d_model = int(d_model)
        d_state = int(d_state)
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if d_state <= 0:
            raise ValueError("d_state must be positive")
        if d_state % 2:
            d_state += 1
        if dt_min <= 0 or dt_max <= 0 or dt_min >= dt_max:
            raise ValueError("Require 0 < dt_min < dt_max")

        log_dt = torch.rand(d_model) * (
            math.log(dt_max) - math.log(dt_min)
        ) + math.log(dt_min)
        c = torch.randn(d_model, d_state // 2, dtype=torch.cfloat)
        log_a_real = torch.log(0.5 * torch.ones(d_model, d_state // 2))
        a_imag = math.pi * torch.arange(d_state // 2).repeat(d_model, 1)

        self.log_dt = nn.Parameter(log_dt)
        self.C = nn.Parameter(torch.view_as_real(c))
        self.log_A_real = nn.Parameter(log_a_real)
        self.A_imag = nn.Parameter(a_imag)

    def forward(self, length):
        length = int(length)
        if length < 1:
            raise ValueError("S4D kernel length must be >= 1")
        dt = torch.exp(self.log_dt)
        c = torch.view_as_complex(self.C)
        a = -torch.exp(self.log_A_real) + 1j * self.A_imag
        dt_a = a * dt.unsqueeze(-1)
        steps = torch.arange(length, device=a.device, dtype=dt.real.dtype)
        vandermonde = torch.exp(dt_a.unsqueeze(-1) * steps)
        c = c * (torch.exp(dt_a) - 1.0) / a
        kernel = 2.0 * torch.einsum("hn,hnl->hl", c, vandermonde).real
        return kernel


class S4DLayer(nn.Module):
    """A compact S4D sequence layer for inputs shaped [B, H, T]."""

    def __init__(self, d_model, d_state=64, dropout=0.0):
        super().__init__()
        self.d_model = int(d_model)
        self.kernel = S4DKernel(d_model=d_model, d_state=d_state)
        self.D = nn.Parameter(torch.randn(self.d_model))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))
        self.output_linear = nn.Sequential(
            nn.Conv1d(self.d_model, 2 * self.d_model, kernel_size=1),
            nn.GLU(dim=1),
        )

    def forward(self, sequence):
        if sequence.ndim != 3:
            raise ValueError(
                f"Expected sequence [B,H,T], got {tuple(sequence.shape)}"
            )
        length = sequence.shape[-1]
        kernel = self.kernel(length)
        kernel_f = torch.fft.rfft(kernel, n=2 * length)
        sequence_f = torch.fft.rfft(sequence, n=2 * length)
        output = torch.fft.irfft(
            sequence_f * kernel_f.unsqueeze(0),
            n=2 * length,
        )[..., :length]
        output = output + sequence * self.D.view(1, -1, 1)
        output = self.dropout(self.activation(output))
        return self.output_linear(output)


class S4DVelocitySmoother(nn.Module):
    """Shared causal S4D smoother applied independently to every slot."""

    def __init__(
        self,
        *,
        d_model=64,
        d_state=64,
        n_layers=1,
        dropout=0.0,
        mode="residual",
        residual_init=0.0,
    ):
        super().__init__()
        mode = str(mode).strip().lower()
        if mode not in {"direct", "full", "residual"}:
            raise ValueError(
                "S4D velocity smoother mode must be 'direct'/'full' "
                f"or 'residual', got {mode!r}"
            )
        self.mode = "direct" if mode == "full" else mode
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.n_layers = int(n_layers)
        if self.n_layers < 1:
            raise ValueError("S4D velocity smoother n_layers must be >= 1")

        self.input_projection = nn.Linear(2, self.d_model)
        self.layers = nn.ModuleList(
            [
                S4DLayer(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    dropout=dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(self.n_layers)]
        )
        self.output_projection = nn.Linear(self.d_model, 2)
        if self.mode == "residual":
            self.residual_scale = nn.Parameter(
                torch.tensor(float(residual_init), dtype=torch.float32)
            )
        else:
            self.register_parameter("residual_scale", None)

    def _s4_delta(self, raw_velocity_px):
        batch, time, particles, channels = raw_velocity_px.shape
        if channels != 2:
            raise ValueError(
                "S4D velocity smoother expects last dimension 2, "
                f"got {channels}"
            )
        flat = raw_velocity_px.permute(0, 2, 1, 3).reshape(
            batch * particles, time, channels
        )
        hidden = self.input_projection(flat).transpose(1, 2)
        for layer, norm in zip(self.layers, self.norms):
            hidden = hidden + layer(hidden)
            hidden = norm(hidden.transpose(1, 2)).transpose(1, 2)
        delta = self.output_projection(hidden.transpose(1, 2))
        return delta.reshape(batch, particles, time, channels).permute(
            0, 2, 1, 3
        )

    def forward(self, position_px, raw_velocity_px=None):
        if raw_velocity_px is None:
            raw_velocity_px = finite_difference_velocity(position_px)
        if raw_velocity_px.ndim != 4 or raw_velocity_px.shape[-1] != 2:
            raise ValueError(
                "Expected raw_velocity_px [B,T,K,2], "
                f"got {tuple(raw_velocity_px.shape)}"
            )
        s4_output = self._s4_delta(raw_velocity_px)
        if self.mode == "residual":
            smoothed = raw_velocity_px + self.residual_scale * s4_output
            residual_scale = self.residual_scale
        else:
            smoothed = s4_output
            residual_scale = raw_velocity_px.new_tensor(0.0)
        diagnostics = {
            "raw_velocity_px": raw_velocity_px,
            "smoothed_velocity_px": smoothed,
            "velocity_smoother_delta_px": smoothed - raw_velocity_px,
            "velocity_smoother_residual_scale": residual_scale,
        }
        return smoothed, diagnostics


def build_velocity_smoother(
    smoother_type="none",
    *,
    mode="residual",
    d_model=64,
    d_state=64,
    n_layers=1,
    dropout=0.0,
    residual_init=0.0,
    fir_window=3,
):
    normalized = "none" if smoother_type is None else str(smoother_type)
    normalized = normalized.strip().lower()
    aliases = {
        "none": "identity",
        "identity": "identity",
        "off": "identity",
        "false": "identity",
        "fir": "fir",
        "moving_average": "fir",
        "s4d": "s4d",
        "s4": "s4d",
    }
    if normalized not in aliases:
        raise ValueError(f"Unknown velocity smoother type: {smoother_type}")
    resolved = aliases[normalized]
    if resolved == "identity":
        return IdentityVelocitySmoother()
    if resolved == "fir":
        return FIRVelocitySmoother(window=fir_window)
    if resolved == "s4d":
        return S4DVelocitySmoother(
            d_model=d_model,
            d_state=d_state,
            n_layers=n_layers,
            dropout=dropout,
            mode=mode,
            residual_init=residual_init,
        )
    raise AssertionError(f"Unhandled velocity smoother type: {resolved}")
