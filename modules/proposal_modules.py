"""
Full-image proposal modules for DDLP proposal-source ablations.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_proposal_type(proposal_type):
    if proposal_type is None:
        return "patch"
    value = str(proposal_type).strip().lower()
    aliases = {
        "patchwise": "patch",
        "patch_proposal": "patch",
        "full_image": "full_image_heatmap",
        "heatmap": "full_image_heatmap",
        "full_image_heatmap_proposal": "full_image_heatmap",
        "mask": "mask_centroid",
        "mask_to_centroid": "mask_centroid",
        "mask_centroid_proposal": "mask_centroid",
    }
    return aliases.get(value, value)


def _conv3x3(in_ch, out_ch, dilation=1, pad_mode="replicate"):
    if pad_mode == "zeros":
        return nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
    return nn.Sequential(
        nn.ReplicationPad2d(dilation),
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=0, dilation=dilation, bias=False),
    )


def _group_norm(ch):
    groups = 4 if ch % 4 == 0 else 1
    return nn.GroupNorm(groups, ch, eps=1e-4)


class _DilatedProposalNet(nn.Module):
    def __init__(self, cdim, out_channels, pad_mode="replicate", backbone="dilated_fcn"):
        super().__init__()
        backbone = str(backbone).strip().lower()
        if backbone in {"dilated_fcn", "small_dilated_segnet"}:
            channels = (32, 32, 64, 64, 64, 32)
            dilations = (1, 1, 2, 4, 8, 1)
        else:
            raise ValueError(
                f"unknown proposal backbone: {backbone}. "
                "Expected 'dilated_fcn' or 'small_dilated_segnet'."
            )

        layers = []
        in_ch = cdim
        for out_ch, dilation in zip(channels, dilations):
            layers.extend([
                _conv3x3(in_ch, out_ch, dilation=dilation, pad_mode=pad_mode),
                _group_norm(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch
        layers.append(nn.Conv2d(in_ch, out_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.GroupNorm):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        return self.net(x)


def _set_final_conv_bias(module, value):
    for submodule in reversed(list(module.modules())):
        if isinstance(submodule, nn.Conv2d):
            if submodule.bias is not None:
                nn.init.constant_(submodule.bias, float(value))
            return


def _coordinate_grid(height, width, device, dtype, kp_range=(-1, 1)):
    y_axis = torch.linspace(kp_range[0], kp_range[1], height, device=device, dtype=dtype)
    x_axis = torch.linspace(kp_range[0], kp_range[1], width, device=device, dtype=dtype)
    try:
        yy, xx = torch.meshgrid(y_axis, x_axis, indexing="ij")
    except TypeError:
        yy, xx = torch.meshgrid(y_axis, x_axis)
    return yy, xx


def _moments_from_nonnegative_maps(weights, kp_range=(-1, 1), eps=1e-8):
    batch_size, n_kp, height, width = weights.shape
    mass = weights.sum(dim=(-2, -1))
    probs = weights / mass.clamp_min(eps).unsqueeze(-1).unsqueeze(-1)
    yy, xx = _coordinate_grid(height, width, weights.device, weights.dtype, kp_range=kp_range)
    yy = yy.view(1, 1, height, width)
    xx = xx.view(1, 1, height, width)

    kp_y = (probs * yy).sum(dim=(-2, -1))
    kp_x = (probs * xx).sum(dim=(-2, -1))
    kp = torch.stack([kp_y, kp_x], dim=-1)

    var_y = (probs * (yy ** 2)).sum(dim=(-2, -1)) - kp_y ** 2
    var_x = (probs * (xx ** 2)).sum(dim=(-2, -1)) - kp_x ** 2
    cov = (probs * yy * xx).sum(dim=(-2, -1)) - kp_y * kp_x
    var = torch.stack([var_y.clamp_min(1e-8), var_x.clamp_min(1e-8), cov], dim=-1)

    entropy = -(probs * probs.clamp_min(eps).log()).sum(dim=(-2, -1))
    entropy = entropy / math.log(float(height * width))
    return kp, var, probs, mass, entropy


class FullImageHeatmapProposal(nn.Module):
    def __init__(self, cdim=3, image_size=64, n_kp=2, kp_range=(-1, 1),
                 pad_mode="replicate", temperature=1.0, backbone="dilated_fcn",
                 scale_head=False, scale_init_logit=0.0):
        super().__init__()
        self.image_size = image_size
        self.n_kp = n_kp
        self.kp_range = kp_range
        self.temperature = float(temperature)
        self.backbone = backbone
        self.scale_head = bool(scale_head)
        self.scale_init_logit = float(scale_init_logit)
        self.net = _DilatedProposalNet(cdim, n_kp, pad_mode=pad_mode, backbone=backbone)
        self.scale_net = (
            _DilatedProposalNet(cdim, 2 * n_kp, pad_mode=pad_mode, backbone=backbone)
            if self.scale_head else None
        )
        self._init_scale_head_bias()

    def reset_parameters(self):
        self.net.reset_parameters()
        if self.scale_net is not None:
            self.scale_net.reset_parameters()
            self._init_scale_head_bias()

    def _init_scale_head_bias(self):
        if self.scale_net is not None:
            _set_final_conv_bias(self.scale_net, self.scale_init_logit)

    def forward(self, x):
        logits = self.net(x)
        batch_size, n_kp, height, width = logits.shape
        temperature = max(self.temperature, 1e-6)
        probs = torch.softmax((logits / temperature).view(batch_size, n_kp, -1), dim=-1)
        probs = probs.view(batch_size, n_kp, height, width)
        kp, var, probs, mass, entropy = _moments_from_nonnegative_maps(
            probs, kp_range=self.kp_range
        )
        score = 1.0 - entropy
        out = {
            "kp": kp,
            "var": var,
            "score": score,
            "maps": probs,
            "logits": logits,
            "mass": mass,
            "area": mass / float(height * width),
            "entropy": entropy,
            "proposal_type": "full_image_heatmap",
        }
        if self.scale_net is not None:
            scale_logits_map = self.scale_net(x)
            scale_logits_map = scale_logits_map.view(
                batch_size, n_kp, 2, height, width
            )
            out["scale_logits_map"] = scale_logits_map
            out["scale_logits_global"] = scale_logits_map.mean(dim=(-2, -1))
            out["scale_logits_local"] = (
                probs[:, :, None] * scale_logits_map
            ).sum(dim=(-2, -1))
        return out


class MaskCentroidProposal(nn.Module):
    def __init__(self, cdim=3, image_size=64, n_kp=2, kp_range=(-1, 1),
                 pad_mode="replicate", activation="softplus", min_mass=1e-3,
                 backbone="small_dilated_segnet"):
        super().__init__()
        self.image_size = image_size
        self.n_kp = n_kp
        self.kp_range = kp_range
        self.activation = str(activation).strip().lower()
        self.min_mass = float(min_mass)
        self.backbone = backbone
        self.net = _DilatedProposalNet(cdim, n_kp, pad_mode=pad_mode, backbone=backbone)

    def reset_parameters(self):
        self.net.reset_parameters()

    def _activate(self, logits):
        if self.activation == "softplus":
            return F.softplus(logits)
        if self.activation == "sigmoid":
            return torch.sigmoid(logits)
        if self.activation == "relu":
            return F.relu(logits)
        raise ValueError(
            f"unknown proposal_mask_activation: {self.activation}. "
            "Expected 'softplus', 'sigmoid', or 'relu'."
        )

    def forward(self, x):
        logits = self.net(x)
        masks = self._activate(logits)
        kp, var, probs, mass, entropy = _moments_from_nonnegative_maps(
            masks, kp_range=self.kp_range
        )
        height, width = masks.shape[-2:]
        area = mass / float(height * width)
        peakness = masks.flatten(-2).amax(dim=-1) / mass.clamp_min(1e-8)
        score = area + peakness
        return {
            "kp": kp,
            "var": var,
            "score": score,
            "maps": masks,
            "mask_probs": probs,
            "logits": logits,
            "mass": mass,
            "area": area,
            "entropy": entropy,
            "peakness": peakness,
            "proposal_type": "mask_centroid",
        }
