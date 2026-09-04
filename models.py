"""
Main DLP and DDLP models.
"""
# imports
import numpy as np
# torch
import torch
import torch.nn.functional as F
import torch.nn as nn
# modules
from modules.modules import KeyPointCNNOriginal, VariationalKeyPointPatchEncoder, CNNDecoder, \
    ObjectDecoderCNN, FCToCNN

from modules.modules import ParticleAttributeEncoder, ParticleFeaturesEncoder, ParticleFilterMixer
from modules.dynamics_modules import DynamicsDLP
from modules.position_dynamics import V2ModeBPositionPrior
from modules.motion_priors.factory import (
    build_position_prior,
    resolve_position_prior_type,
)
from modules.attribute_dynamics import (
    AttributeDynamicsDLP,
    normalize_attribute_prior_type,
)
from modules.proposal_selection import (
    ENTMAX_METHODS,
    SLOT_ATTENTION_METHODS,
    ProposalSlotAttention,
    is_legacy_proposal_selection,
    normalize_proposal_selection_method,
    proposal_scores_from_variance,
    select_soft_nms_entmax,
    select_topk_variance,
    select_variance_nms,
    soft_assign_proposals,
    standardize_scores,
)
from modules.proposal_modules import (
    FullImageHeatmapProposal,
    MaskCentroidProposal,
    normalize_proposal_type,
)
# util functions
from utils.util_func import reparameterize, create_masks_fast, spatial_transform, calc_model_size
from utils.loss_functions import (
    ChamferLossKL,
    calc_kl,
    calc_kl_beta_dist,
    calc_kl_diag_gaussians,
    calc_reconstruction_loss,
    VGGDistance,
)
from utils.scale_utils import norm_scale_to_logits, scale_logits_to_norm, validate_scale_bounds
from utils.finite_tracking import check_tracking_tensor


def _canonical_scale_mode(mode):
    if mode is None:
        return "framewise_debug"
    mode_l = str(mode).strip().lower()
    if mode_l in ("framewise", "framewise_debug"):
        return "framewise_debug"
    if mode_l in ("first", "first_frame"):
        return "first_frame"
    if mode_l in ("burnin", "burnin_mean", "static_burnin_mean", "context_mean"):
        return "burnin_mean"
    if mode_l in (
        "proposal_moment",
        "proposal_moment_static",
        "geometric_moment",
        "burnin_moment",
        "moment_static",
    ):
        return "proposal_moment"
    if mode_l in (
        "proposal_global_head",
        "proposal_head_global",
        "global_proposal_head",
        "global_scale_head",
    ):
        return "proposal_global_head"
    if mode_l in (
        "proposal_local_head",
        "proposal_head_local",
        "local_proposal_head",
        "local_scale_head",
        "proposal_scale_head",
    ):
        return "proposal_local_head"
    if mode_l in (
        "proposal_local_head_framewise",
        "proposal_head_local_framewise",
        "local_proposal_head_framewise",
        "proposal_scale_head_framewise",
    ):
        return "proposal_local_head_framewise"
    if mode_l in ("fixed", "fixed_scale"):
        return "fixed"
    raise ValueError(
        f"unknown scale_mode: {mode}. "
        "Expected 'framewise_debug', 'first_frame', 'burnin_mean', "
        "'proposal_moment', 'proposal_global_head', "
        "'proposal_local_head', 'proposal_local_head_framewise', or 'fixed'."
    )


def _scale_mode_uses_proposal_static_scale(mode):
    return _canonical_scale_mode(mode) in {
        "proposal_moment",
        "proposal_global_head",
        "proposal_local_head",
    }


def _scale_mode_uses_proposal_framewise_residual(mode):
    return _canonical_scale_mode(mode) == "proposal_local_head_framewise"


def _scale_mode_uses_proposal_head(mode):
    return (
        _scale_mode_uses_proposal_static_scale(mode)
        or _scale_mode_uses_proposal_framewise_residual(mode)
    )


def _canonical_scale_decode_mode(mode):
    if mode is None:
        return "spatial_transform_only"
    mode_l = str(mode).strip().lower()
    if mode_l in ("spatial_transform_only", "renderer_only", "stn_only"):
        return "spatial_transform_only"
    raise ValueError(
        f"unknown scale_decode_mode: {mode}. "
        "Only 'spatial_transform_only' is currently supported."
    )


def _canonical_dynamics_prior_type(prior_type, dataset_name=None):
    return resolve_position_prior_type(prior_type, dataset_name)


def _canonical_posterior_position_mode(mode):
    if mode is None:
        return "legacy"
    mode_l = str(mode).strip().lower()
    if mode_l in {"legacy", "global_deterministic_flag"}:
        return "legacy"
    if mode_l in {"stochastic_conditional", "conditional"}:
        return "stochastic_conditional"
    raise ValueError(
        f"unknown posterior_position_mode: {mode}. "
        "Expected 'legacy' or 'stochastic_conditional'."
    )


def _build_local_grid(h, w, device, dtype):
    y_lin = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
    x_lin = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
    try:
        yy, xx = torch.meshgrid(y_lin, x_lin, indexing='ij')
    except TypeError:
        yy, xx = torch.meshgrid(y_lin, x_lin)
    return yy, xx


def _alpha_centroid_yx(alpha_maps, eps=1e-6):
    h, w = alpha_maps.shape[-2:]
    yy, xx = _build_local_grid(h, w, alpha_maps.device, alpha_maps.dtype)
    view_shape = (1,) * (alpha_maps.ndim - 2) + (h, w)
    yy = yy.view(*view_shape)
    xx = xx.view(*view_shape)
    mass = alpha_maps.sum(dim=(-2, -1))
    denom = mass + eps
    mu_y = (alpha_maps * yy).sum(dim=(-2, -1)) / denom
    mu_x = (alpha_maps * xx).sum(dim=(-2, -1)) / denom
    centroid_yx = torch.stack([mu_y, mu_x], dim=-1)
    valid_mask = mass > eps
    return centroid_yx, valid_mask


def _canonical_composition_mode(mode):
    if mode is None:
        return "legacy_depth"
    mode_l = str(mode).strip().lower()
    if mode_l in ("additive_alpha", "premult_alpha"):
        return "premult_alpha"
    if mode_l in ("legacy", "legacy_depth", "depth", "depth_softmax"):
        return "legacy_depth"
    return mode_l


def _canonical_recenter_weight_mode(mode):
    if mode is None:
        return "alpha"
    mode_l = str(mode).strip().lower()
    if mode_l in ("alpha", "alpha_mask"):
        return "alpha"
    if mode_l in ("alpha_rgb_bgdiff", "alpha_bgdiff", "foreground_residual"):
        return "alpha_rgb_bgdiff"
    if mode_l in ("rgb_bgdiff", "rgb_residual", "foreground_rgb_residual"):
        return "rgb_bgdiff"
    raise ValueError(
        f"unknown recenter_weight_mode: {mode}. "
        "Expected 'alpha', 'alpha_rgb_bgdiff', or 'rgb_bgdiff'."
    )


class FgDLP(nn.Module):
    def __init__(self, cdim=3, enc_channels=(16, 16, 32), prior_channels=(16, 16, 32), image_size=64, n_kp=1,
                 pad_mode='replicate', sigma=1.0, dropout=0.0,
                 patch_size=16, n_kp_enc=20, n_kp_prior=20, learned_feature_dim=16,
                 kp_range=(-1, 1), kp_activation="tanh", anchor_s=0.25,
                 use_resblock=False, use_correlation_heatmaps=True, enable_enc_attn=False,
                 filtering_heuristic='variance', use_depth=True, use_transparency=True,
                 use_scale=True, fixed_scale_value=None, use_recentering=False,
                 recenter_update_position=True, composition_mode="legacy_depth",
                 recenter_weight_mode="alpha", proposal_type="patch",
                 n_proposal_candidates=None,
                 proposal_heatmap_temperature=1.0, proposal_backbone="dilated_fcn",
                 proposal_mask_activation="softplus", proposal_min_mass=1e-3,
                 proposal_scale_head=False, proposal_scale_init_logit=0.0,
                 scale_min=None, scale_max=None,
                 posterior_logvar_parameterization="unbounded",
                 posterior_std_min_px=0.1, posterior_std_init_px=0.5,
                 posterior_std_max_px=4.0):
        super(FgDLP, self).__init__()
        """
        DLP Foreground Module -- extract objects from an image
        cdim: channels of the input image (3...)
        enc_channels: channels for the posterior CNN (takes in the whole image)
        prior_channels: channels for prior CNN (takes in patches)
        n_kp: number of kp to extract from each (!) patch
        n_kp_prior: number of kp to filter from the set of prior kp (of size n_kp x num_patches)
        n_kp_enc: number of posterior kp to be learned (this is the actual number of kp that will be learnt)
        pad_mode: padding for the CNNs, 'zeros' or  'replicate' (default)
        sigma: the prior std of the KP
        dropout: dropout for the CNNs. We don't use it though...
        patch_size: patch size for the prior KP proposals network (not to be confused with the glimpse size)
        kp_range: the range of keypoints, can be [-1, 1] (default) or [0,1]
        learned_feature_dim: the latent visual features dimensions extracted from glimpses.
        kp_activation: the type of activation to apply on the keypoints: "tanh" for kp_range [-1, 1], "sigmoid" for [0, 1]
        anchor_s: defines the glimpse size as a ratio of image_size (e.g., 0.25 for image_size=128 -> glimpse_size=32)
        use_correlation_heatmaps: use correlation heatmaps as input to model particle properties (e.g., xy offset)
        enable_enc_attn: enable attention between patches features in the particle encoder
        filtering heuristic: filtering heuristic to filter prior keypoints,['distance', 'variance', 'random', 'none']
        """
        self.image_size = image_size
        self.sigma = sigma
        self.dropout = dropout
        self.kp_range = kp_range
        self.num_patches = int((image_size // patch_size) ** 2)
        self.n_kp = n_kp
        self.n_kp_total = self.n_kp * self.num_patches
        self.n_kp_prior = min(self.n_kp_total, n_kp_prior)
        self.n_kp_enc = n_kp_enc
        self.kp_activation = kp_activation
        self.patch_size = patch_size
        self.anchor_patch_s = patch_size / image_size
        self.features_dim = int(image_size // (2 ** (len(enc_channels) - 1)))
        self.learned_feature_dim = learned_feature_dim
        assert learned_feature_dim > 0, "learned_feature_dim must be greater than 0"
        self.anchor_s = anchor_s
        self.use_depth = use_depth
        self.use_transparency = use_transparency
        self.use_scale = use_scale
        self.use_recentering = use_recentering
        self.recenter_update_position = bool(recenter_update_position)
        self.composition_mode = _canonical_composition_mode(composition_mode)
        self.recenter_weight_mode = _canonical_recenter_weight_mode(recenter_weight_mode)
        self.proposal_type = normalize_proposal_type(proposal_type)
        self.n_proposal_candidates = (
            n_kp_enc if n_proposal_candidates is None else int(n_proposal_candidates)
        )
        if self.proposal_type != "patch" and self.n_proposal_candidates < self.n_kp_enc:
            raise ValueError(
                "n_proposal_candidates must be >= n_kp_enc for full-image proposal modules. "
                f"Got n_proposal_candidates={self.n_proposal_candidates}, n_kp_enc={self.n_kp_enc}."
            )
        self.proposal_heatmap_temperature = float(proposal_heatmap_temperature)
        self.proposal_backbone = str(proposal_backbone).strip().lower()
        self.proposal_mask_activation = str(proposal_mask_activation).strip().lower()
        self.proposal_min_mass = float(proposal_min_mass)
        self.proposal_scale_head = bool(proposal_scale_head)
        self.proposal_scale_init_logit = float(proposal_scale_init_logit)
        self.scale_min, self.scale_max = validate_scale_bounds(scale_min, scale_max)
        self.fixed_scale_value = anchor_s if fixed_scale_value is None else fixed_scale_value
        self.obj_patch_size = np.round(anchor_s * (image_size - 1)).astype(int)
        self.exclusive_patches = False
        self.cdim = cdim
        self.use_resblock = use_resblock
        self.use_correlation_heatmaps = use_correlation_heatmaps
        self.enable_enc_attn = enable_enc_attn
        self.register_buffer('fixed_scale_logit',
                             torch.tensor(
                                 norm_scale_to_logits(
                                     self.fixed_scale_value, self.scale_min, self.scale_max
                                 ),
                                 dtype=torch.float32,
                             ))
        assert filtering_heuristic in ['distance', 'variance',
                                       'random', 'none'], f'unknown filtering heuristic: {filtering_heuristic}'
        self.filtering_heuristic = filtering_heuristic

        # prior
        self.prior = VariationalKeyPointPatchEncoder(cdim=cdim, channels=prior_channels, image_size=image_size,
                                                     n_kp=n_kp, kp_range=self.kp_range,
                                                     patch_size=patch_size,
                                                     pad_mode=pad_mode, sigma=sigma, dropout=dropout,
                                                     learnable_logvar=False, learned_feature_dim=0,
                                                     use_resblock=self.use_resblock)
        if self.proposal_type == "patch":
            self.proposal_module = None
        elif self.proposal_type == "full_image_heatmap":
            self.proposal_module = FullImageHeatmapProposal(
                cdim=cdim, image_size=image_size, n_kp=self.n_proposal_candidates, kp_range=kp_range,
                pad_mode=pad_mode, temperature=self.proposal_heatmap_temperature,
                backbone=self.proposal_backbone,
                scale_head=self.proposal_scale_head,
                scale_init_logit=self.proposal_scale_init_logit,
            )
        elif self.proposal_type == "mask_centroid":
            self.proposal_module = MaskCentroidProposal(
                cdim=cdim, image_size=image_size, n_kp=self.n_proposal_candidates, kp_range=kp_range,
                pad_mode=pad_mode, activation=self.proposal_mask_activation,
                min_mass=self.proposal_min_mass, backbone=self.proposal_backbone
            )
        else:
            raise ValueError(
                f"unknown proposal_type: {proposal_type}. "
                "Expected 'patch', 'full_image_heatmap', or 'mask_centroid'."
            )

        # posterior encoder
        if self.filtering_heuristic == 'none':
            # no filtering at all - we need a module that maps n_kp_prior -> n_kp_enc
            self.particle_mixer = ParticleFilterMixer(anchor_size=anchor_s, image_size=image_size,
                                                      margin=0, ch=cdim, n_kp_prior=self.n_kp_total,
                                                      n_kp_enc=self.n_kp_enc,
                                                      cnn_channels=prior_channels,
                                                      scale_min=self.scale_min,
                                                      scale_max=self.scale_max)
        else:
            self.particle_mixer = nn.Identity()
        # attribute encoder - anchor (z_a), offset (z_o), scale (z_s), transparency (z_t) and depth (z_d)
        self.particle_attribute_enc = ParticleAttributeEncoder(anchor_size=anchor_s, image_size=image_size,
                                                               margin=0, ch=cdim,
                                                               kp_activation=kp_activation,
                                                               use_resblock=self.use_resblock,
                                                               max_offset=1.0, cnn_channels=prior_channels,
                                                               use_correlation_heatmaps=use_correlation_heatmaps,
                                                               enable_attn=self.enable_enc_attn, attn_dropout=0.0,
                                                               scale_min=self.scale_min,
                                                               scale_max=self.scale_max,
                                                               posterior_logvar_parameterization=posterior_logvar_parameterization,
                                                               posterior_std_min_px=posterior_std_min_px,
                                                               posterior_std_init_px=posterior_std_init_px,
                                                               posterior_std_max_px=posterior_std_max_px)
        # appearance encoder - visual features encoder (z_f)
        self.particle_features_enc = ParticleFeaturesEncoder(anchor_s, learned_feature_dim,
                                                             image_size,
                                                             cnn_channels=prior_channels,
                                                             margin=0, enable_attn=self.enable_enc_attn,
                                                             attn_dropout=0.0,
                                                             scale_min=self.scale_min,
                                                             scale_max=self.scale_max)

        # object decoder
        self.object_dec = ObjectDecoderCNN(patch_size=(self.obj_patch_size, self.obj_patch_size), num_chans=4,
                                           bottleneck_size=learned_feature_dim, use_resblock=self.use_resblock)
        self.init_weights()

    def get_parameters(self, prior=True, encoder=True, decoder=True):
        parameters = []
        if prior:
            if self.proposal_module is None:
                parameters.extend(list(self.prior.parameters()))
            else:
                parameters.extend(list(self.proposal_module.parameters()))
        if encoder:
            parameters.extend(list(self.particle_mixer.parameters()))
            parameters.extend(list(self.particle_attribute_enc.parameters()))
            # parameters.extend(list(self.particle_attribute_enc_dyn.parameters()))
            parameters.extend(list(self.particle_features_enc.parameters()))
        if decoder:
            parameters.extend(list(self.object_dec.parameters()))
        return parameters

    def set_require_grad(self, prior_value=True, enc_value=True, dec_value=True):
        # prior
        for param in self.prior.parameters():
            param.requires_grad = prior_value and self.proposal_module is None
        if self.proposal_module is not None:
            for param in self.proposal_module.parameters():
                param.requires_grad = prior_value
        # encoder
        for param in self.particle_mixer.parameters():
            param.requires_grad = enc_value
        for param in self.particle_attribute_enc.parameters():
            param.requires_grad = enc_value
        # for param in self.particle_attribute_enc_dyn.parameters():
        #     param.requires_grad = enc_value
        for param in self.particle_features_enc.parameters():
            param.requires_grad = enc_value
        # decoder
        for param in self.object_dec.parameters():
            param.requires_grad = dec_value

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # use pytorch's default
                pass
        if self.proposal_module is not None and hasattr(self.proposal_module, "_init_scale_head_bias"):
            self.proposal_module._init_scale_head_bias()

    def reset_position_logvar_outputs(self):
        self.particle_attribute_enc.reset_position_logvar_outputs()

    def _constant_scale_like(self, reference, normalized=False):
        scalar = self.fixed_scale_value if normalized else float(self.fixed_scale_logit.item())
        scalar_t = torch.tensor(scalar, device=reference.device, dtype=reference.dtype)
        return torch.ones_like(reference) * scalar_t

    def _scale_logits_to_norm(self, scale_logits):
        return scale_logits_to_norm(scale_logits, scale_min=self.scale_min, scale_max=self.scale_max)

    def _prepare_recenter_background(self, bg_reference, dec_objects):
        bsz, _, _, patch_h, patch_w = dec_objects.shape
        if bg_reference is None:
            bg_reference = torch.ones(
                1, self.cdim, 1, 1, device=dec_objects.device, dtype=dec_objects.dtype
            )
        else:
            bg_reference = bg_reference.to(device=dec_objects.device, dtype=dec_objects.dtype)

        if bg_reference.dim() == 1:
            bg_reference = bg_reference.view(1, self.cdim, 1, 1)
        elif bg_reference.dim() == 2:
            bg_reference = bg_reference[:, :, None, None]
        elif bg_reference.dim() == 4 and bg_reference.shape[-2:] != (1, 1):
            bg_reference = bg_reference.mean(dim=(-2, -1), keepdim=True)
        elif bg_reference.dim() == 5 and bg_reference.shape[-2:] != (patch_h, patch_w):
            bg_reference = bg_reference.mean(dim=(-2, -1), keepdim=True)

        if bg_reference.dim() == 4:
            if bg_reference.shape[0] == 1 and bsz != 1:
                bg_reference = bg_reference.expand(bsz, -1, -1, -1)
            bg_reference = bg_reference[:, None]
        elif bg_reference.dim() == 5:
            if bg_reference.shape[0] == 1 and bsz != 1:
                bg_reference = bg_reference.expand(bsz, -1, -1, -1, -1)
        else:
            raise ValueError(
                f"Unsupported recenter background shape: {tuple(bg_reference.shape)}"
            )
        return bg_reference

    def _recenter_weight_maps(self, dec_objects, bg_reference=None):
        alpha_patch = dec_objects[:, :, 0]
        if self.recenter_weight_mode == "alpha":
            return alpha_patch
        if self.recenter_weight_mode == "alpha_rgb_bgdiff":
            rgb_patch = dec_objects[:, :, 1:]
            bg_patch = self._prepare_recenter_background(bg_reference, dec_objects)
            bgdiff_sq = (rgb_patch - bg_patch).pow(2).sum(dim=2)
            return alpha_patch * bgdiff_sq
        if self.recenter_weight_mode == "rgb_bgdiff":
            rgb_patch = dec_objects[:, :, 1:]
            bg_patch = self._prepare_recenter_background(bg_reference, dec_objects)
            return (rgb_patch - bg_patch).pow(2).sum(dim=2)
        raise RuntimeError(f"Unhandled recenter_weight_mode: {self.recenter_weight_mode}")

    def _recenter_decoded_objects(self, dec_objects, z_kp, z_scale=None, bg_reference=None, eps=1e-6):
        weight_patch = self._recenter_weight_maps(dec_objects, bg_reference=bg_reference)
        mu_local_yx, valid_mask = _alpha_centroid_yx(weight_patch, eps=eps)
        shift_local = mu_local_yx
        bsz, n_kp, ch, patch_h, patch_w = dec_objects.shape
        dec_objects_flat = dec_objects.reshape(-1, ch, patch_h, patch_w)
        shift_flat = shift_local.reshape(-1, shift_local.shape[-1])
        unit_scale = torch.ones_like(shift_flat)
        out_dims = (dec_objects_flat.shape[0], ch, patch_h, patch_w)
        recentered = spatial_transform(dec_objects_flat, shift_flat, unit_scale, out_dims, inverse=False)
        recentered = recentered.view_as(dec_objects)
        if z_scale is None:
            scale_norm = torch.full_like(z_kp, patch_h / self.image_size)
        else:
            scale_norm = self._scale_logits_to_norm(z_scale)
        delta = scale_norm * mu_local_yx
        delta = torch.where(valid_mask.unsqueeze(-1), delta, torch.zeros_like(delta))
        z_kp_recentered = z_kp + delta
        valid_mask = valid_mask[:, :, None, None, None]
        recentered = torch.where(valid_mask, recentered, dec_objects)
        if self.recenter_update_position:
            return recentered, z_kp_recentered
        return recentered, z_kp

    def encode_all(self, x, deterministic=False, noisy=False, warmup=False, kp_init=None, cropped_objects_prev=None,
                   scale_prev=None, refinement_iter=False, with_offset=True, offset_scale=1.0,
                   sample_position=None, use_mean_for_features=False, scale_override=None,
                   scale_reference=None, finite_context=None):
        """
        2-stage encoding:
        0. if kp_init is None: create evenly spaced anchors. kp_init is z_base.
        1. attributes encoding: obj_on (z_t), depth (z_d), offset (z_o) and scale (z_s) encoding:
            produces [obj_on_a, obj_on_b] / [mu, logvar].
        2. features (z_f) encoding: [mu, logvar]
        """
        # kp_init: [batch_size, n_kp, 2] in [-1, 1]
        batch_size, ch, h, w = x.shape
        
        # 0. create or filter anchors
        if kp_init is None:
            # randomly sample n_kp_enc kp
            mu = torch.rand(batch_size, self.n_kp_enc, 2, device=x.device) * 2 - 1  # in [-1, 1]
        elif kp_init.shape[1] > self.n_kp_enc:
            mu = kp_init[:, :self.n_kp_enc]
        else:
            mu = kp_init
        logvar = torch.zeros_like(mu)
        z_base = mu + 0.0 * logvar  # deterministic value for chamfer-kl
        kp_heatmap = None  # backward compatibility, this is not used
        offset_scale_t = torch.as_tensor(offset_scale, device=x.device, dtype=x.dtype)
        
        # 1. posterior offsets and scale, it is okay of scale_prev is None
        # scale_override is used by static proposal-moment scale: it supplies
        # a geometric log-scale mean and deliberately removes the learned
        # residual from the scale mean.
        if scale_override is not None:
            scale_override = scale_override.to(device=x.device, dtype=x.dtype)
            if scale_override.ndim == 2:
                scale_override = scale_override.unsqueeze(-1)
            if scale_override.shape[-1] == 1:
                scale_override = scale_override.expand(-1, -1, 2)
            if scale_override.shape != (batch_size, self.n_kp_enc, 2):
                raise ValueError(
                    "scale_override must have shape [B,n_kp_enc,2] or [B,n_kp_enc,1]; "
                    f"got {tuple(scale_override.shape)} for B={batch_size}, n_kp_enc={self.n_kp_enc}"
                )
        scale_context = (
            scale_override.detach()
            if scale_override is not None
            else (
                scale_prev
                if scale_prev is not None
                else (
                    scale_reference.detach()
                    if scale_reference is not None
                    else None
                )
            )
        )
        scale_in = None if (noisy or warmup) else scale_context
        cropped_objects_prev = None if (noisy or warmup) else cropped_objects_prev
        particle_stats_dict = self.particle_attribute_enc(x, z_base.detach(),
                                                          previous_objects=cropped_objects_prev,
                                                          z_scale=scale_in,
                                                          finite_context=finite_context)
        
        # first iteration encodes the refined anchor (z_a), then a second one to lock on target better (z_o)
        if refinement_iter:
            mu_offset = particle_stats_dict['mu']
            mu = z_base + offset_scale_t * mu_offset
            z_base = mu + 0.0 * logvar
            if scale_override is not None:
                scale_prev = scale_override.detach()
            elif scale_reference is not None:
                scale_prev = (
                    scale_reference + particle_stats_dict['mu_scale']
                ).detach()
            elif scale_prev is None:
                scale_prev = None if (noisy or warmup) else particle_stats_dict['mu_scale'].detach()
            cropped_objects_prev = None if (noisy or warmup) else cropped_objects_prev
            particle_stats_dict = self.particle_attribute_enc(x, z_base.detach(),
                                                              previous_objects=cropped_objects_prev,
                                                              z_scale=scale_prev,
                                                              finite_context=finite_context)

        if with_offset:
            mu_offset_raw = particle_stats_dict['mu']
            logvar_offset = particle_stats_dict['logvar']
        else:
            mu_offset_raw = torch.zeros_like(particle_stats_dict['mu'])
            logvar_offset = torch.zeros_like(particle_stats_dict['logvar'])
        mu_offset = offset_scale_t * mu_offset_raw
        
        mu_scale = particle_stats_dict['mu_scale']
        logvar_scale = particle_stats_dict['logvar_scale']
        if scale_override is not None:
            mu_scale = scale_override
        elif scale_reference is not None:
            mu_scale = scale_reference + mu_scale
        if not self.use_scale:
            mu_scale = self._constant_scale_like(mu_scale)
            logvar_scale = torch.zeros_like(mu_scale)

        lobj_on_a = particle_stats_dict['lobj_on_a']
        lobj_on_b = particle_stats_dict['lobj_on_b']
        if finite_context is not None:
            check_tracking_tensor(
                torch.stack((lobj_on_a, lobj_on_b), dim=-1),
                tensor_name="raw Beta logits",
                timestep=finite_context["timestep"],
                video_indices=finite_context.get("video_indices"),
            )
        mu_depth = particle_stats_dict['mu_depth']
        logvar_depth = particle_stats_dict['logvar_depth']
        if not self.use_depth:
            mu_depth = torch.zeros_like(mu_depth)
            logvar_depth = torch.zeros_like(mu_depth)
        
        # final position
        mu_tot = z_base + mu_offset
        logvar_tot = logvar_offset

        # obj_on distribution (Beta)
        if self.use_transparency:
            obj_on_a = lobj_on_a.exp().clamp_min(1e-5)
            obj_on_b = lobj_on_b.exp().clamp_min(1e-5)
            obj_on_beta_dist = torch.distributions.Beta(obj_on_a, obj_on_b)
        else:
            obj_on_a = torch.ones(batch_size, self.n_kp_enc, device=x.device, dtype=mu_tot.dtype)
            obj_on_b = torch.ones_like(obj_on_a)
            obj_on_beta_dist = None

        # reparameterize
        if sample_position is None:
            sample_position = not deterministic
        if not sample_position:
            z = mu_tot
            z_offset = mu_offset
        else:
            if with_offset:
                z_offset = offset_scale_t * reparameterize(mu_offset_raw, logvar_offset)
                z = z_base + z_offset
            else:
                z = mu_tot
                z_offset = mu_offset

        if deterministic:
            z_scale = mu_scale
            z_depth = mu_depth
            z_obj_on = obj_on_beta_dist.mean if self.use_transparency else torch.ones_like(obj_on_a)
        else:
            z_scale = reparameterize(mu_scale, logvar_scale) if self.use_scale else mu_scale
            z_depth = reparameterize(mu_depth, logvar_depth) if self.use_depth else mu_depth
            z_obj_on = obj_on_beta_dist.rsample() if self.use_transparency else torch.ones_like(obj_on_a)

        # during warm-up and noisy stages we use small values around the patch size for the scale
        if self.use_scale and z_scale is not None and noisy:
            anchor_size = self.anchor_s
            z_scale = 0.0 * z_scale + (np.log(anchor_size / (1 - anchor_size + 1e-5)) + 0.1 * torch.randn_like(z_scale))
        # to avoid null cases where obj_on -> 0, we noise its values during the noisy stage
        # z_obj_on = z_obj_on if not noisy else (0.0 * z_obj_on + 1.0)

        if warmup:
            z_base = z_base.detach()
            z = z.detach()
            z_scale = z_scale.detach()

        # 2. posterior attributes: obj_on, depth and visual features
        feature_position = mu_tot if use_mean_for_features else z
        obj_enc_out = self.particle_features_enc(
            x, feature_position, z_scale=z_scale.detach()
        )

        mu_features = obj_enc_out['mu_features']
        logvar_features = obj_enc_out['logvar_features']
        cropped_objects = obj_enc_out['cropped_objects']

        # reparameterize
        if deterministic:
            z_features = mu_features
        else:
            z_features = reparameterize(mu_features, logvar_features)

        encode_dict = {'mu': mu, 'logvar': logvar, 'z_base': z_base, 'z': z, 'kp_heatmap': kp_heatmap,
                       'mu_features': mu_features, 'logvar_features': logvar_features, 'z_features': z_features,
                       'obj_on_a': obj_on_a, 'obj_on_b': obj_on_b, 'obj_on': z_obj_on,
                       'mu_depth': mu_depth, 'logvar_depth': logvar_depth, 'z_depth': z_depth,
                       'cropped_objects': cropped_objects,
                       'mu_scale': mu_scale, 'logvar_scale': logvar_scale, 'z_scale': z_scale,
                       'mu_offset': mu_offset, 'logvar_offset': logvar_offset, 'z_offset': z_offset,
                       'offset_scale': offset_scale_t.expand_as(mu_offset[..., :1]),
                       'scale_reference': scale_reference}
        return encode_dict

    def _format_prior_return(self, kp_p, var_kp_p=None, proposal_aux=None, return_var=False, return_aux=False):
        if return_var and return_aux:
            return kp_p, var_kp_p, proposal_aux
        if return_var:
            return kp_p, var_kp_p
        if return_aux:
            return kp_p, proposal_aux
        return kp_p

    def encode_dense_prior(self, x_prior, return_aux=False):
        if self.proposal_module is not None:
            proposal_out = self.proposal_module(x_prior)
            kp_p = proposal_out["kp"]
            var_kp_p = proposal_out["var"]
            return (kp_p, var_kp_p, proposal_out) if return_aux else (kp_p, var_kp_p)

        # encodes all patch-wise prior keypoints before filtering/top-k selection
        kp_p, var_kp_p = self.prior(x_prior, global_kp=True)
        kp_p = kp_p.view(x_prior.shape[0], -1, 2)  # [batch_size, n_kp_total, 2]
        var_kp_p = var_kp_p.view(x_prior.shape[0], kp_p.shape[1], -1)  # [batch_size, n_kp_total, 3]
        proposal_aux = {
            "kp": kp_p,
            "var": var_kp_p,
            "score": proposal_scores_from_variance(var_kp_p),
            "proposal_type": "patch",
        }
        return (kp_p, var_kp_p, proposal_aux) if return_aux else (kp_p, var_kp_p)

    def encode_prior(self, x, x_prior=None, filtering_heuristic='variance', k=None,
                     return_var=False, return_aux=False):
        # encodes prior keypoints by patchifying the image and applying spatial-softmax
        if k is None:
            k = self.n_kp_prior
        if x_prior is None:
            x_prior = x
        kp_p, var_kp_p, proposal_aux = self.encode_dense_prior(x_prior, return_aux=True)
        if self.proposal_module is not None:
            return self._format_prior_return(
                kp_p, var_kp_p, proposal_aux, return_var=return_var, return_aux=return_aux
            )
        k = min(int(k), kp_p.shape[1])
        if filtering_heuristic == 'distance':
            # filter proposals by distance to the patches' center
            dist_from_center = self.prior.get_distance_from_patch_centers(kp_p, global_kp=True)
            _, indices = torch.topk(dist_from_center, k=k, dim=-1, largest=True)
            batch_indices = torch.arange(kp_p.shape[0]).view(-1, 1).to(kp_p.device)
            kp_p = kp_p[batch_indices, indices]
            var_kp_p = var_kp_p[batch_indices, indices]
            proposal_aux = {**proposal_aux, "selected_indices": indices}
        elif filtering_heuristic == 'variance':
            total_var = var_kp_p.sum(-1)
            _, indices = torch.topk(total_var, k=k, dim=-1, largest=False)
            batch_indices = torch.arange(kp_p.shape[0]).view(-1, 1).to(kp_p.device)
            kp_p = kp_p[batch_indices, indices]
            var_kp_p = var_kp_p[batch_indices, indices]
            proposal_aux = {**proposal_aux, "selected_indices": indices}
        elif filtering_heuristic == 'none':
            return self._format_prior_return(
                kp_p, var_kp_p, proposal_aux, return_var=return_var, return_aux=return_aux
            )
        else:
            # alternatively, just sample random kp
            indices = torch.randperm(kp_p.shape[1], device=kp_p.device)[:k]
            kp_p = kp_p[:, indices]
            var_kp_p = var_kp_p[:, indices]
            proposal_aux = {**proposal_aux, "selected_indices": indices}
        return self._format_prior_return(
            kp_p, var_kp_p, proposal_aux, return_var=return_var, return_aux=return_aux
        )

    def proposal_local_scale_reference(self, proposal_aux):
        """Select per-frame proposal-local scale logits for encoded slots."""
        if proposal_aux is None or proposal_aux.get("scale_logits_local") is None:
            raise ValueError(
                "proposal-local framewise scale requires proposal scale logits"
            )
        scale_logits = proposal_aux["scale_logits_local"]
        if scale_logits.ndim != 3 or scale_logits.shape[-1] != 2:
            raise ValueError(
                "Expected proposal scale logits [B,N,2], got "
                f"{tuple(scale_logits.shape)}"
            )
        indices = proposal_aux.get("selected_indices")
        if indices is not None:
            batch_indices = torch.arange(
                scale_logits.shape[0], device=scale_logits.device
            ).view(-1, 1)
            return scale_logits[batch_indices, indices.to(scale_logits.device)]
        if scale_logits.shape[1] < self.n_kp_enc:
            raise ValueError(
                "proposal-local framewise scale needs at least n_kp_enc "
                f"candidates, got {scale_logits.shape[1]}"
            )
        return scale_logits[:, :self.n_kp_enc]

    def translate_patches(self, kp_batch, patches_batch, scale=None, translation=None, scale_normalized=False):
        """
        translate patches to be centered around given keypoints
        kp_batch: [bs, n_kp, 2] in [-1, 1]
        patches: [bs, n_kp, ch_patches, patch_size, patch_size]
        scale: None or [bs, n_kp, 2] or [bs, n_kp, 1]
        translation: None or [bs, n_kp, 2] or [bs, n_kp, 1] (delta from kp)
        scale_normalized: False if scale is not in [0, 1]
        :return: translated_padded_patches [bs, n_kp, ch, img_size, img_size]
        """
        batch_size, n_kp, ch_patch, patch_size, _ = patches_batch.shape
        img_size = self.image_size
        if scale is None:
            z_scale = (patch_size / img_size) * torch.ones_like(kp_batch)
        else:
            # normalize to [0, 1]
            if scale_normalized:
                z_scale = scale
            else:
                z_scale = self._scale_logits_to_norm(scale)  # -> [0, 1]
        z_pos = kp_batch.reshape(-1, kp_batch.shape[-1])  # [bs * n_kp, 2]
        z_scale = z_scale.view(-1, z_scale.shape[-1])  # [bs * n_kp, 2]
        patches_batch = patches_batch.reshape(-1, *patches_batch.shape[2:])
        out_dims = (batch_size * n_kp, ch_patch, img_size, img_size)
        trans_patches_batch = spatial_transform(patches_batch, z_pos, z_scale, out_dims, inverse=True)
        trans_padded_patches_batch = trans_patches_batch.view(batch_size, n_kp, *trans_patches_batch.shape[1:])
        # [bs, n_kp, ch, img_size, img_size]
        return trans_padded_patches_batch

    def get_objects_alpha_rgb(self, z_kp, z_features, z_scale=None, translation=None, noisy=False,
                              recenter_bg=None):
        # decode the latent particles into RGBA glimpses and place them on the canvas
        dec_objects = self.object_dec(z_features)  # [bs * n_kp, 4, patch_size, patch_size]
        dec_objects = dec_objects.view(-1, self.n_kp_enc,
                                       *dec_objects.shape[1:])  # [bs, n_kp, 4, patch_size, patch_size]
        if self.use_recentering:
            dec_objects, z_kp = self._recenter_decoded_objects(
                dec_objects, z_kp, z_scale=z_scale, bg_reference=recenter_bg
            )
        # translate patches - place the decoded glimpses on the canvas
        dec_objects_trans = self.translate_patches(z_kp, dec_objects, z_scale, translation)
        dec_objects_trans = dec_objects_trans.clamp(0, 1)  # STN can change values to be < 0
        # dec_objects_trans: [bs, n_kp, 3, im_size, im_size]
        # multiply by alpha channel
        a_obj, rgb_obj = torch.split(dec_objects_trans, [1, 3], dim=2)

        if noisy:
            a_obj = a_obj + 0.1 * torch.randn_like(a_obj)
            a_obj = a_obj.clamp(0, 1)
        return dec_objects, a_obj, rgb_obj

    def get_objects_alpha_rgb_with_depth(self, a_obj, rgb_obj, obj_on, z_depth, eps=1e-5):
        # stitching the glimpses by factoring the alpha maps and the particle's inferred depth
        # obj_on: [bs, n_kp, 1]
        # z_depth: [bs, n_kp, 1]
        # turn off inactive particles
        a_obj = obj_on[:, :, None, None, None] * a_obj  # [bs, n_kp, 1, im_size, im_size]
        rgba_obj = a_obj * rgb_obj
        # importance map
        importance_map = a_obj * torch.sigmoid(-z_depth[:, :, :, None, None])
        # normalize
        importance_map = importance_map / (torch.sum(importance_map, dim=1, keepdim=True) + eps)
        # this imitates softmax to move objects on the depth axis
        dec_objects_trans = (rgba_obj * importance_map).sum(dim=1)
        alpha_mask = 1.0 - (importance_map * a_obj).sum(dim=1)
        a_obj = importance_map * a_obj
        return a_obj, alpha_mask, dec_objects_trans

    def get_objects_alpha_rgb_premult_alpha(self, a_obj, rgb_obj, obj_on):
        # additive premultiplied-alpha composition in image space
        a_obj = obj_on[:, :, None, None, None] * a_obj
        rgba_obj = a_obj * rgb_obj
        dec_objects_trans = rgba_obj.sum(dim=1).clamp(0, 1)
        alpha_total = a_obj.sum(dim=1).clamp(0, 1)
        bg_mask = (1.0 - alpha_total).clamp(0, 1)
        return a_obj, bg_mask, dec_objects_trans

    def decode_objects(self, z_kp, z_features, obj_on, z_scale=None, translation=None, noisy=False, z_depth=None,
                       recenter_bg=None):
        # stitching the decoded latent particles -> RGB, factoring the alpha maps and depths
        dec_objects, a_obj, rgb_obj = self.get_objects_alpha_rgb(z_kp, z_features, z_scale=z_scale,
                                                                 translation=translation, noisy=noisy,
                                                                 recenter_bg=recenter_bg)
        if self.composition_mode == "premult_alpha":
            alpha_masks, bg_mask, dec_objects_trans = self.get_objects_alpha_rgb_premult_alpha(
                a_obj, rgb_obj, obj_on=obj_on
            )
        else:
            alpha_masks, bg_mask, dec_objects_trans = self.get_objects_alpha_rgb_with_depth(
                a_obj, rgb_obj, obj_on=obj_on, z_depth=z_depth
            )
        return dec_objects, dec_objects_trans, alpha_masks, bg_mask

    def decode_all(self, z, z_features, obj_on, z_depth=None, noisy=False, z_scale=None, recenter_bg=None):
        # a wrapper function to decode latent particles into and RGB image (no bg)
        object_dec_out = self.decode_objects(
            z, z_features, obj_on, noisy=noisy, z_depth=z_depth, z_scale=z_scale,
            recenter_bg=recenter_bg
        )
        dec_objects, dec_objects_trans, alpha_masks, bg_mask = object_dec_out

        decoder_out = {'dec_objects': dec_objects, 'dec_objects_trans': dec_objects_trans,
                       'bg_mask': bg_mask, 'alpha_masks': alpha_masks}

        return decoder_out

    def forward(self, x, deterministic=False, x_prior=None, warmup=False, noisy=False,
                cropped_objects_prev=None, mu_scale_prev=None, train_prior=True, refinement_iter=False,
                recenter_bg=None, offset_scale=1.0,
                proposal_scale_framewise_residual=False):
        # refinement_iter: do another encoding step to get a better lock on the object's position (z_a + z_o)
        # first, extract prior KP proposals
        # prior proposals
        kp_p, proposal_aux = self.encode_prior(
            x, x_prior=x_prior, filtering_heuristic=self.filtering_heuristic, return_aux=True
        )
        kp_init = kp_p if train_prior else (0.0 * kp_p + kp_p.detach())  # 0.0 * kp_p is because of distributed training
        if self.filtering_heuristic == 'none':
            # n_kp_prior -> n_kp_enc
            kp_init = self.particle_mixer(x, kp_init)
        scale_reference = (
            self.proposal_local_scale_reference(proposal_aux)
            if proposal_scale_framewise_residual
            else None
        )
        encoder_out = self.encode_all(x, deterministic=deterministic, noisy=noisy, warmup=warmup, kp_init=kp_init,
                                      cropped_objects_prev=cropped_objects_prev, scale_prev=mu_scale_prev,
                                      refinement_iter=refinement_iter, offset_scale=offset_scale,
                                      scale_reference=scale_reference)
        # detach for the kl-divergence
        kp_p = kp_p.detach()
        mu = encoder_out['mu']
        logvar = encoder_out['logvar']
        z_base = encoder_out['z_base']
        z = encoder_out['z']
        mu_offset = encoder_out['mu_offset']
        logvar_offset = encoder_out['logvar_offset']
        z_offset = encoder_out['z_offset']
        kp_heatmap = encoder_out['kp_heatmap']
        mu_features = encoder_out['mu_features']
        logvar_features = encoder_out['logvar_features']
        z_features = encoder_out['z_features']
        obj_on = encoder_out['obj_on']
        obj_on_a = encoder_out['obj_on_a']
        obj_on_b = encoder_out['obj_on_b']
        mu_depth = encoder_out['mu_depth']
        logvar_depth = encoder_out['logvar_depth']
        z_depth = encoder_out['z_depth']
        cropped_objects = encoder_out['cropped_objects']
        mu_scale = encoder_out['mu_scale']
        logvar_scale = encoder_out['logvar_scale']
        z_scale = encoder_out['z_scale']

        obj_on_sample = obj_on

        decoder_out = self.decode_all(
            z, z_features, obj_on_sample, z_depth, noisy=noisy, z_scale=z_scale,
            recenter_bg=recenter_bg
        )
        dec_objects = decoder_out['dec_objects']
        dec_objects_trans = decoder_out['dec_objects_trans']
        bg_mask = decoder_out['bg_mask']
        alpha_masks = decoder_out['alpha_masks']

        output_dict = {}
        output_dict['kp_p'] = kp_p
        output_dict['proposal_aux'] = proposal_aux
        output_dict['mu'] = mu
        output_dict['logvar'] = logvar
        output_dict['z_base'] = z_base
        output_dict['z'] = z
        output_dict['mu_offset'] = mu_offset
        output_dict['logvar_offset'] = logvar_offset
        output_dict['offset_scale'] = encoder_out.get('offset_scale', None)
        output_dict['mu_features'] = mu_features
        output_dict['logvar_features'] = logvar_features
        output_dict['z_features'] = z_features
        output_dict['bg_mask'] = bg_mask
        output_dict['cropped_objects_original'] = cropped_objects
        output_dict['obj_on_a'] = obj_on_a
        output_dict['obj_on_b'] = obj_on_b
        output_dict['obj_on'] = obj_on
        output_dict['dec_objects_original'] = dec_objects
        output_dict['dec_objects'] = dec_objects_trans
        output_dict['mu_depth'] = mu_depth
        output_dict['logvar_depth'] = logvar_depth
        output_dict['z_depth'] = z_depth
        output_dict['mu_scale'] = mu_scale
        output_dict['logvar_scale'] = logvar_scale
        output_dict['z_scale'] = z_scale
        output_dict['scale_reference'] = encoder_out.get('scale_reference')
        output_dict['alpha_masks'] = alpha_masks

        return output_dict


class BgDLP(nn.Module):
    def __init__(self, cdim=3, enc_channels=(16, 16, 32), image_size=64, pad_mode='replicate', dropout=0.0,
                 learned_feature_dim=16, n_kp_enc=10, use_resblock=False):
        super(BgDLP, self).__init__()
        """
        DLP Background Module -- encode a latent for the (masked) background, z_bg
        Basically, just a convolutional-based encoder used in standard VAEs
        cdim: channels of the input image (3...)
        enc_channels: channels for the posterior CNN (takes in the whole image)
        pad_mode: padding for the CNNs, 'zeros' or  'replicate' (default)
        learned_feature_dim: the latent visual features dimensions extracted from glimpses.
        """
        self.image_size = image_size
        self.dropout = dropout
        self.features_dim = int(image_size // (2 ** (len(enc_channels) - 1)))
        self.learned_feature_dim = learned_feature_dim
        assert learned_feature_dim > 0, "learned_feature_dim must be greater than 0"
        self.cdim = cdim
        self.n_kp_enc = 32
        self.use_resblock = use_resblock

        # encoder
        self.bg_cnn_enc = KeyPointCNNOriginal(cdim=cdim, channels=enc_channels, image_size=image_size,
                                              n_kp=self.n_kp_enc,
                                              pad_mode=pad_mode, use_resblock=self.use_resblock)
        bg_enc_output_dim = self.learned_feature_dim * 2  # [mu_features, sigma_features]
        self.bg_enc = nn.Sequential(nn.Linear(self.n_kp_enc * self.features_dim ** 2, 256),
                                    nn.ReLU(True),
                                    nn.Linear(256, 256),
                                    nn.ReLU(True),
                                    nn.Linear(256, bg_enc_output_dim))
        # decoder
        decoder_n_kp = self.n_kp_enc
        self.latent_to_feat_map = FCToCNN(target_hw=self.features_dim, n_ch=decoder_n_kp,
                                          features_dim=self.learned_feature_dim, pad_mode=pad_mode,
                                          use_resblock=self.use_resblock)
        self.dec = CNNDecoder(cdim=cdim, channels=enc_channels, image_size=image_size, in_ch=decoder_n_kp,
                              pad_mode=pad_mode, use_resblock=self.use_resblock)
        self.init_weights()

    def get_parameters(self, prior=True, encoder=True, decoder=True):
        parameters = []
        if encoder:
            parameters.extend(list(self.bg_cnn_enc.parameters()))
            parameters.extend(list(self.bg_enc.parameters()))
        if decoder:
            parameters.extend(list(self.dec.parameters()))
            parameters.extend(list(self.latent_to_feat_map.parameters()))
        return parameters

    def set_require_grad(self, prior_value=True, enc_value=True, dec_value=True):
        for param in self.bg_cnn_enc.parameters():
            param.requires_grad = enc_value
        for param in self.bg_enc.parameters():
            param.requires_grad = enc_value
        for param in self.dec.parameters():
            param.requires_grad = dec_value
        for param in self.latent_to_feat_map.parameters():
            param.requires_grad = dec_value

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # use pytorch's default
                pass

    def encode_bg_features(self, x, masks=None):
        # x: [bs, ch, image_size, image_size]
        # masks: [bs, 1, image_size, image_size]
        batch_size, _, features_dim, _ = x.shape
        # bg features
        if masks is not None:
            x_in = x * masks
        else:
            x_in = x
        _, cnn_features = self.bg_cnn_enc(x_in)
        cnn_features = cnn_features.view(batch_size, -1)  # flatten
        bg_enc_out = self.bg_enc(cnn_features)  # [bs,, 2 * learned_features_dim]
        mu_bg, logvar_bg = bg_enc_out.chunk(2, dim=-1)

        return mu_bg, logvar_bg

    def encode_all(self, x, masks=None, deterministic=False):
        # encode background
        mu_bg, logvar_bg = self.encode_bg_features(x, masks)
        if deterministic:
            z_bg = mu_bg
        else:
            z_bg = reparameterize(mu_bg, logvar_bg)
        z_kp = torch.zeros(mu_bg.shape[0], 1, 2, device=x.device, dtype=torch.float)
        encode_dict = {'mu_bg': mu_bg, 'logvar_bg': logvar_bg, 'z_bg': z_bg, 'z_kp': z_kp}
        return encode_dict

    def decode_all(self, z_features):
        feature_maps = self.latent_to_feat_map(z_features)
        bg_rec = self.dec(feature_maps)
        return bg_rec

    def forward(self, x, masks=None, deterministic=False):
        encoder_out = self.encode_all(x, masks, deterministic)
        mu_bg = encoder_out['mu_bg']
        logvar_bg = encoder_out['logvar_bg']
        z_bg = encoder_out['z_bg']
        z_kp = encoder_out['z_kp']
        bg_rec = self.decode_all(z_bg)
        output_dict = {'mu_bg': mu_bg, 'logvar_bg': logvar_bg, 'z_bg': z_bg, 'z_kp': z_kp, 'bg_rec': bg_rec}
        return output_dict


# single-image deep latent particles
class ObjectDLP(nn.Module):
    def __init__(self, cdim=3, enc_channels=(16, 16, 32), prior_channels=(16, 16, 32), image_size=64, n_kp=1,
                 pad_mode='replicate', sigma=1.0, dropout=0.0,
                 patch_size=16, n_kp_enc=20, n_kp_prior=20, learned_feature_dim=16,
                 bg_learned_feature_dim=None,
                 kp_range=(-1, 1), kp_activation="tanh", anchor_s=0.25, use_tracking=False,
                 use_resblock=False, scale_std=0.3, offset_std=0.2, obj_on_alpha=0.1, obj_on_beta=0.1,
                 use_correlation_heatmaps=False, enable_enc_attn=False, filtering_heuristic='variance',
                 use_depth=True, use_transparency=True, use_scale=True, fixed_scale_value=None,
                 use_recentering=False, recenter_update_position=True,
                 use_fg_derived_bg_mask=True, use_additive_composition=False,
                 recenter_weight_mode="alpha"):
        super(ObjectDLP, self).__init__()
        """
        cdim: channels of the input image (3...)
        enc_channels: channels for the posterior CNN (takes in the whole image)
        prior_channels: channels for prior CNN (takes in patches)
        n_kp: number of kp to extract from each (!) patch
        n_kp_prior: number of kp to filter from the set of prior kp (of size n_kp x num_patches)
        n_kp_enc: number of posterior kp to be learned (this is the actual number of kp that will be learnt)
        pad_mode: padding for the CNNs, 'zeros' or  'replicate' (default)
        sigma: the prior std of the KP
        dropout: dropout for the CNNs. We don't use it though...
        patch_size: patch size for the prior KP proposals network (not to be confused with the glimpse size)
        kp_range: the range of keypoints, can be [-1, 1] (default) or [0,1]
        learned_feature_dim: the latent visual features dimensions extracted from glimpses.
        bg_learned_feature_dim: the latent visual features dimensions extracted from masked bg. None-> =learned_feature_dim
        kp_activation: the type of activation to apply on the keypoints: "tanh" for kp_range [-1, 1], "sigmoid" for [0, 1]
        anchor_s: defines the glimpse size as a ratio of image_size (e.g., 0.25 for image_size=128 -> glimpse_size=32)
        scale_std: prior std for the scale
        offset_std: prior std for the offset
        obj_on_alpha: prior alpha (Beta distribution) for obj_on
        obj_on_beta: prior beta (Beta distribution) for obj_on
        enable_enc_attn: enable attention between patches in the particle encoder
        use_tracking: use tracking mechanism
        use_correlation_heatmaps: use correlation heatmaps for tracking
        filtering heuristic: filtering heuristic to filter prior keypoints,['distance', 'variance', 'random', 'none']
        """
        self.image_size = image_size
        self.sigma = sigma
        self.dropout = dropout
        self.kp_range = kp_range
        self.num_patches = int((image_size // patch_size) ** 2)
        self.n_kp = n_kp
        self.n_kp_total = self.n_kp * self.num_patches
        self.n_kp_prior = min(self.n_kp_total, n_kp_prior)
        self.n_kp_enc = n_kp_enc
        self.kp_activation = kp_activation
        self.patch_size = patch_size
        self.features_dim = int(image_size // (2 ** (len(enc_channels) - 1)))
        self.learned_feature_dim = learned_feature_dim
        assert learned_feature_dim > 0, "learned_feature_dim must be greater than 0"
        self.bg_learned_feature_dim = learned_feature_dim if bg_learned_feature_dim is None else bg_learned_feature_dim
        assert self.bg_learned_feature_dim > 0, "bg_learned_feature_dim must be greater than 0"
        self.anchor_s = anchor_s
        self.use_depth = use_depth
        self.use_transparency = use_transparency
        self.use_scale = use_scale
        self.use_recentering = use_recentering
        self.recenter_update_position = bool(recenter_update_position)
        self.recenter_weight_mode = _canonical_recenter_weight_mode(recenter_weight_mode)
        self.use_fg_derived_bg_mask = use_fg_derived_bg_mask
        self.use_additive_composition = use_additive_composition
        self.obj_patch_size = np.round(anchor_s * image_size).astype(int)
        # print(f'object patch size: {self.obj_patch_size}')
        self.cdim = cdim
        self.use_resblock = use_resblock
        self.use_tracking = use_tracking
        self.use_correlation_heatmaps = use_correlation_heatmaps and self.use_tracking
        self.enable_enc_attn = enable_enc_attn
        assert filtering_heuristic in ['distance', 'variance',
                                       'random', 'none'], f'unknown filtering heuristic: {filtering_heuristic}'
        self.filtering_heuristic = filtering_heuristic

        # priors
        self.register_buffer('logvar_kp', torch.log(torch.tensor(sigma ** 2)))
        self.register_buffer('mu_scale_prior',
                             torch.tensor(np.log(0.75 * self.anchor_s / (1 - 0.75 * self.anchor_s + 1e-5))))
        self.register_buffer('logvar_scale_p', torch.log(torch.tensor(scale_std ** 2)))
        self.register_buffer('logvar_offset_p', torch.log(torch.tensor(offset_std ** 2)))
        self.register_buffer('obj_on_a_p', torch.tensor(obj_on_alpha))
        self.register_buffer('obj_on_b_p', torch.tensor(obj_on_beta))

        # foreground module
        self.fg_module = FgDLP(cdim=cdim, enc_channels=enc_channels, prior_channels=prior_channels,
                               image_size=image_size, n_kp=n_kp, pad_mode=pad_mode,
                               sigma=sigma, dropout=dropout, patch_size=patch_size, n_kp_enc=n_kp_enc,
                               n_kp_prior=n_kp_prior, learned_feature_dim=learned_feature_dim, kp_range=kp_range,
                               kp_activation=kp_activation, anchor_s=anchor_s,
                               use_resblock=self.use_resblock,
                               use_correlation_heatmaps=use_correlation_heatmaps, enable_enc_attn=enable_enc_attn,
                               filtering_heuristic=filtering_heuristic, use_depth=use_depth,
                               use_transparency=use_transparency, use_scale=use_scale,
                               fixed_scale_value=fixed_scale_value, use_recentering=use_recentering,
                               recenter_update_position=self.recenter_update_position,
                               recenter_weight_mode=self.recenter_weight_mode)

        # background module
        self.bg_module = BgDLP(cdim=cdim, enc_channels=enc_channels, image_size=image_size, pad_mode=pad_mode,
                               dropout=dropout, learned_feature_dim=self.bg_learned_feature_dim, n_kp_enc=n_kp_enc,
                               use_resblock=self.use_resblock)
        self.init_weights()

    def get_parameters(self, prior=True, encoder=True, decoder=True):
        parameters = []
        parameters.extend(self.fg_module.get_parameters(prior, encoder, decoder))
        parameters.extend(self.bg_module.get_parameters(prior, encoder, decoder))
        return parameters

    def set_require_grad(self, prior_value=True, enc_value=True, dec_value=True):
        self.fg_module.set_require_grad(prior_value, enc_value, dec_value)
        self.bg_module.set_require_grad(prior_value, enc_value, dec_value)

    def init_weights(self):
        self.fg_module.init_weights()
        self.bg_module.init_weights()

    def _compose_bg_fg(self, bg, dec_objects_trans, bg_mask):
        if self.use_additive_composition:
            return bg + dec_objects_trans
        if self.use_fg_derived_bg_mask:
            return bg_mask * bg + dec_objects_trans
        # If FG-derived masks are disabled and additive is off, fall back to additive compositing.
        return bg + dec_objects_trans

    def info(self):
        log_str = f'prior (patch) kp filtering: {self.n_kp_total} -> prior kp: {self.n_kp_prior}\n'
        log_str += f'prior (patch) kp filtering method: {self.filtering_heuristic}\n'
        log_str += f'prior patch size: {self.patch_size}\n'
        log_str += f'# posterior particles: {self.n_kp_enc}\n'
        log_str += f'particle visual feature dim: {self.learned_feature_dim}\n'
        log_str += f'bg visual feature dim: {self.bg_learned_feature_dim}\n'
        log_str += f'posterior object patch size: {self.obj_patch_size}\n'
        log_str += f'minimal latent flags: scale={self.use_scale}, depth={self.use_depth}, transparency={self.use_transparency}, recenter={self.use_recentering}, recenter_update_position={self.recenter_update_position}, recenter_weight_mode={self.recenter_weight_mode}\n'
        # cnns output sizes
        # prior
        prior_cnn_size = self.fg_module.prior.enc.conv_output_size
        # posterior - objects
        fg_cnn_size = self.fg_module.particle_attribute_enc.cnn.conv_output_size
        # posterior - bg
        bg_cnn_size = self.bg_module.bg_cnn_enc.conv_output_size
        log_str += f'cnn pre-pool out sizes: prior-{prior_cnn_size}, obj enc-{fg_cnn_size}, bg enc-{bg_cnn_size}\n'
        # object decoder
        dec_upsample_l = int(np.log(self.fg_module.object_dec.patch_size[0]) // np.log(2)) - 3
        log_str += f'object decoder # upsampling layers: {dec_upsample_l}\n'
        # tracking
        log_str += f'tracking: {self.use_tracking}, correlation maps for tracking: {self.use_correlation_heatmaps}\n'
        # num parameters and model size
        size_dict = calc_model_size(self)
        size_mb = size_dict['size_mb']
        n_params = size_dict['n_params']
        log_str += f'trainable parameters: {n_params} ({n_params / (10 ** 6):.4f}M)\n'
        log_str += f'estimated size on disk: {size_mb:.3f}MB\n'
        return log_str

    def get_bg_mask_from_particle_glimpses(self, z, z_obj_on, mask_size):
        """
        generates a mask based on particles position and the scale. Masks are squares.
        """
        obj_fmap_masks = create_masks_fast(z.detach(), anchor_s=self.anchor_s, feature_dim=mask_size)
        obj_fmap_masks = obj_fmap_masks.clamp(0, 1) * z_obj_on[:, :, None, None, None].detach()
        bg_mask = 1 - obj_fmap_masks.squeeze(2).sum(1, keepdim=True).clamp(0, 1)
        return bg_mask

    def fg_sequential_opt(self, x, deterministic=False, x_prior=None, warmup=False, noisy=False, reshape=True,
                          train_prior=False, decode=True):
        """
        sequential encoding per-timestep, for tracking purposes
        reshape: whether to reshape to [bs * timestep_horizon, ...]
        train_prior: should the prior (proposal) keypoints have gradients
        num_static_frames: the number of frames that are optimized w.r.t the constant prior and not the dynamics
        """
        # x: [bs, T + 1, ...]
        batch_size, timestep_horizon = x.size(0), x.size(1)
        num_static_frames = timestep_horizon
        if x_prior is None:
            # should be None in the single-image setting
            x_prior = x
        # for the first time step, standard encoding
        filtering_heuristic = 'random' if (warmup or noisy) else self.filtering_heuristic
        kp_p = self.fg_module.encode_prior(x[:, :num_static_frames].reshape(-1, *x.shape[2:]),
                                           x_prior=x_prior[:, :num_static_frames].reshape(-1, *x_prior.shape[2:]),
                                           filtering_heuristic=filtering_heuristic)
        kp_p = kp_p.reshape(batch_size, num_static_frames, *kp_p.shape[1:])  # [bs, n_stat_frames, n_kp_p, 2]
        kp_p = kp_p if train_prior else kp_p.detach()
        kp_init = kp_p[:, 0]  # first timestep
        if self.filtering_heuristic == 'none':
            # n_kp_prior -> n_kp_enc
            kp_init = self.fg_module.particle_mixer(x[:, 0], kp_init)
        fg_dict = self.fg_module.encode_all(x[:, 0], deterministic=deterministic, warmup=warmup, noisy=noisy,
                                            kp_init=kp_init, refinement_iter=True)
        kp_p = kp_p.detach()  # freeze w.r.t to kl-divergence
        # kp_p = fg_dict['kp_p']
        mu = fg_dict['mu']
        logvar = fg_dict['logvar']
        z_base = fg_dict['z_base']
        z = fg_dict['z']
        mu_offset = fg_dict['mu_offset']
        logvar_offset = fg_dict['logvar_offset']
        mu_features = fg_dict['mu_features']
        logvar_features = fg_dict['logvar_features']
        z_features = fg_dict['z_features']
        cropped_objects = fg_dict['cropped_objects']
        obj_on_a = fg_dict['obj_on_a']
        obj_on_b = fg_dict['obj_on_b']
        z_obj_on = fg_dict['obj_on']
        mu_depth = fg_dict['mu_depth']
        logvar_depth = fg_dict['logvar_depth']
        z_depth = fg_dict['z_depth']
        mu_scale = fg_dict['mu_scale']
        logvar_scale = fg_dict['logvar_scale']
        z_scale = fg_dict['z_scale']

        # initialize lists to collect all outputs
        mus, logvars, zs, z_bases = [mu], [logvar], [z], [z_base]
        mu_offsets, logvar_offsets = [mu_offset], [logvar_offset]
        mu_featuress, logvar_featuress, z_featuress = [mu_features], [logvar_features], [z_features]
        cropped_objectss = [cropped_objects]
        obj_on_as, obj_on_bs, z_obj_ons = [obj_on_a], [obj_on_b], [z_obj_on]
        mu_depths, logvar_depths, z_depths = [mu_depth], [logvar_depth], [z_depth]
        mu_scales, logvar_scales, z_scales = [mu_scale], [logvar_scale], [z_scale]

        for i in range(1, timestep_horizon):
            # tracking, search for mu_tot in the area of the previous mu
            mu_prev = zs[-1].detach()
            cropped_objects_prev = cropped_objectss[-1].detach()
            cropped_objects_prev = cropped_objects_prev.view(-1, *cropped_objects_prev.shape[2:])
            mu_scale_prev = z_scales[-1].detach()
            fg_dict = self.fg_module.encode_all(x[:, i], deterministic=deterministic, warmup=warmup,
                                                noisy=noisy, kp_init=mu_prev,
                                                cropped_objects_prev=cropped_objects_prev, scale_prev=mu_scale_prev)
            mu = fg_dict['mu']
            logvar = fg_dict['logvar']
            z_base = fg_dict['z_base']
            z = fg_dict['z']
            mu_offset = fg_dict['mu_offset']
            logvar_offset = fg_dict['logvar_offset']
            mu_features = fg_dict['mu_features']
            logvar_features = fg_dict['logvar_features']
            z_features = fg_dict['z_features']
            cropped_objects = fg_dict['cropped_objects']
            obj_on_a = fg_dict['obj_on_a']
            obj_on_b = fg_dict['obj_on_b']
            z_obj_on = fg_dict['obj_on']
            mu_depth = fg_dict['mu_depth']
            logvar_depth = fg_dict['logvar_depth']
            z_depth = fg_dict['z_depth']
            mu_scale = fg_dict['mu_scale']
            logvar_scale = fg_dict['logvar_scale']
            z_scale = fg_dict['z_scale']

            mus.append(mu)
            logvars.append(logvar)
            z_bases.append(z_base)
            zs.append(z)
            mu_offsets.append(mu_offset)
            logvar_offsets.append(logvar_offset)
            mu_featuress.append(mu_features)
            logvar_featuress.append(logvar_features)
            z_featuress.append(z_features)
            cropped_objectss.append(cropped_objects)
            obj_on_as.append(obj_on_a)
            obj_on_bs.append(obj_on_b)
            z_obj_ons.append(z_obj_on)
            mu_depths.append(mu_depth)
            logvar_depths.append(logvar_depth)
            z_depths.append(z_depth)
            mu_scales.append(mu_scale)
            logvar_scales.append(logvar_scale)
            z_scales.append(z_scale)

        # pad the kp proposals (prior) tensor, only care about t=[0, num_static_frames]
        num_pad = len(mus) - kp_p.shape[1]
        if num_pad > 0:
            kp_p_pad = kp_p[:, -1:].detach()
            kp_p = torch.cat([kp_p, kp_p_pad.repeat(1, num_pad, 1, 1)], dim=1)
        kp_ps = kp_p
        mus = torch.stack(mus, dim=1)
        logvars = torch.stack(logvars, dim=1)
        z_bases = torch.stack(z_bases, dim=1)
        zs = torch.stack(zs, dim=1)
        mu_offsets = torch.stack(mu_offsets, dim=1)
        logvar_offsets = torch.stack(logvar_offsets, dim=1)
        mu_featuress = torch.stack(mu_featuress, dim=1)
        logvar_featuress = torch.stack(logvar_featuress, dim=1)
        z_featuress = torch.stack(z_featuress, dim=1)
        cropped_objectss = torch.stack(cropped_objectss, dim=1)
        obj_on_as = torch.stack(obj_on_as, dim=1)
        obj_on_bs = torch.stack(obj_on_bs, dim=1)
        z_obj_ons = torch.stack(z_obj_ons, dim=1)
        mu_depths = torch.stack(mu_depths, dim=1)
        logvar_depths = torch.stack(logvar_depths, dim=1)
        z_depths = torch.stack(z_depths, dim=1)
        mu_scales = torch.stack(mu_scales, dim=1)
        logvar_scales = torch.stack(logvar_scales, dim=1)
        z_scales = torch.stack(z_scales, dim=1)

        # decode
        if decode:
            # reshape to [bs * timestep_horizon, ...]
            zs_dec = zs.view(-1, *zs.shape[2:])
            z_featuress_dec = z_featuress.view(-1, *z_featuress.shape[2:])
            z_obj_ons_dec = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
            z_depths_dec = z_depths.view(-1, *z_depths.shape[2:])
            z_scales_dec = z_scales.view(-1, *z_scales.shape[2:])
            decoder_out = self.fg_module.decode_all(zs_dec, z_featuress_dec, z_obj_ons_dec, z_depths_dec, noisy=noisy,
                                                    z_scale=z_scales_dec)
            dec_objectss = decoder_out['dec_objects']
            dec_objects_transs = decoder_out['dec_objects_trans']
            bg_masks = decoder_out['bg_mask']
            alpha_maskss = decoder_out['alpha_masks']
        else:
            dec_objectss = None
            dec_objects_transs = None
            bg_masks = None
            alpha_maskss = None

        if reshape:
            # reshape to [bs * timestep_horizon, ...]
            kp_ps = kp_ps.view(-1, *kp_ps.shape[2:])
            mus = mus.view(-1, *mus.shape[2:])
            logvars = logvars.view(-1, *logvars.shape[2:])
            z_bases = z_bases.view(-1, *z_bases.shape[2:])
            zs = zs.view(-1, *zs.shape[2:])
            mu_offsets = mu_offsets.view(-1, *mu_offsets.shape[2:])
            logvar_offsets = logvar_offsets.view(-1, *logvar_offsets.shape[2:])
            mu_featuress = mu_featuress.view(-1, *mu_featuress.shape[2:])
            logvar_featuress = logvar_featuress.view(-1, *logvar_featuress.shape[2:])
            z_featuress = z_featuress.view(-1, *z_featuress.shape[2:])
            cropped_objectss = cropped_objectss.view(-1, *cropped_objectss.shape[2:])
            obj_on_as = obj_on_as.view(-1, *obj_on_as.shape[2:])
            obj_on_bs = obj_on_bs.view(-1, *obj_on_bs.shape[2:])
            z_obj_ons = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
            mu_depths = mu_depths.view(-1, *mu_depths.shape[2:])
            logvar_depths = logvar_depths.view(-1, *logvar_depths.shape[2:])
            z_depths = z_depths.view(-1, *z_depths.shape[2:])
            mu_scales = mu_scales.view(-1, *mu_scales.shape[2:])
            logvar_scales = logvar_scales.view(-1, *logvar_scales.shape[2:])
            z_scales = z_scales.view(-1, *z_scales.shape[2:])
        else:
            if decode:
                # reshape to [bs, timestep_horizon, ...]
                bg_masks = bg_masks.view(-1, timestep_horizon, *bg_masks.shape[1:])
                dec_objectss = dec_objectss.view(-1, timestep_horizon, *dec_objectss.shape[1:])
                dec_objects_transs = dec_objects_transs.view(-1, timestep_horizon, *dec_objects_transs.shape[1:])
                alpha_maskss = alpha_maskss.view(-1, timestep_horizon, *alpha_maskss.shape[1:])

        output_dict = {'kp_p': kp_ps, 'mu': mus, 'logvar': logvars, 'z_base': z_bases, 'z': zs, 'mu_offset': mu_offsets,
                       'logvar_offset': logvar_offsets, 'mu_features': mu_featuress,
                       'logvar_features': logvar_featuress, 'z_features': z_featuress, 'bg_mask': bg_masks,
                       'cropped_objects_original': cropped_objectss, 'obj_on_a': obj_on_as, 'obj_on_b': obj_on_bs,
                       'obj_on': z_obj_ons, 'dec_objects_original': dec_objectss, 'dec_objects': dec_objects_transs,
                       'mu_depth': mu_depths, 'logvar_depth': logvar_depths, 'z_depth': z_depths, 'mu_scale': mu_scales,
                       'logvar_scale': logvar_scales, 'z_scale': z_scales, 'alpha_masks': alpha_maskss}
        return output_dict

    def encode_all(self, x, deterministic=False, noisy=False, warmup=False, bg_masks_from_fg=False, train_prior=True,
                   cropped_objects_prev=None, scale_prev=None, refinement_iter=True):
        # a wrapper function to convert RGB image to latent particles
        if len(x.shape) == 5 and self.use_tracking:
            # tracking
            # x: [batch_size, T, ch, w, h]
            return self.fg_sequential_opt(x, deterministic=deterministic, noisy=noisy, warmup=warmup,
                                          train_prior=train_prior, decode=False)
        # foreground
        # x: [batch_size, ch, w, h]
        filtering_heuristic = 'random' if (warmup or noisy) else self.filtering_heuristic
        kp_p = self.fg_module.encode_prior(x, x_prior=x, filtering_heuristic=filtering_heuristic)
        kp_init = kp_p if train_prior else (0.0 * kp_p + kp_p.detach())  # 0.0 * kp_p is because of distributed training
        if self.filtering_heuristic == 'none':
            # mlp-mixer
            kp_init = self.fg_module.particle_mixer(x, kp_init)

        fg_dict = self.fg_module.encode_all(x, deterministic=deterministic, noisy=noisy, warmup=warmup, kp_init=kp_init,
                                            cropped_objects_prev=cropped_objects_prev, scale_prev=scale_prev,
                                            refinement_iter=refinement_iter)
        mu = fg_dict['mu']
        logvar = fg_dict['logvar']
        z_base = fg_dict['z_base']
        z = fg_dict['z']
        kp_heatmap = fg_dict['kp_heatmap']
        mu_features = fg_dict['mu_features']
        logvar_features = fg_dict['logvar_features']
        z_features = fg_dict['z_features']
        obj_on_a = fg_dict['obj_on_a']
        obj_on_b = fg_dict['obj_on_b']
        z_obj_on = fg_dict['obj_on']
        mu_depth = fg_dict['mu_depth']
        logvar_depth = fg_dict['logvar_depth']
        z_depth = fg_dict['z_depth']
        cropped_objects = fg_dict['cropped_objects']
        mu_scale = fg_dict['mu_scale']
        logvar_scale = fg_dict['logvar_scale']
        z_scale = fg_dict['z_scale']
        mu_offset = fg_dict['mu_offset']
        logvar_offset = fg_dict['logvar_offset']
        z_offset = fg_dict['z_offset']

        # background
        if self.use_fg_derived_bg_mask:
            if bg_masks_from_fg:
                with torch.no_grad():
                    fg_dec_out = self.fg_module.decode_all(z, z_features, z_obj_on, z_depth=z_depth, noisy=noisy,
                                                           z_scale=z_scale)
                bg_mask = fg_dec_out['bg_mask']
            else:
                bg_mask = self.get_bg_mask_from_particle_glimpses(z, z_obj_on, mask_size=x.shape[-1])
            bg_enc_mask = bg_mask
        else:
            bg_mask = torch.ones(z.shape[0], 1, x.shape[-1], x.shape[-1], device=x.device, dtype=x.dtype)
            bg_enc_mask = None
        bg_dict = self.bg_module.encode_all(x, bg_enc_mask, deterministic)
        mu_bg = bg_dict['mu_bg']
        logvar_bg = bg_dict['logvar_bg']
        z_bg = bg_dict['z_bg']
        z_kp_bg = bg_dict['z_kp']

        encode_dict = {'mu': mu, 'logvar': logvar, 'z': z, 'z_base': z_base, 'kp_heatmap': kp_heatmap,
                       'mu_features': mu_features,
                       'logvar_features': logvar_features, 'z_features': z_features,
                       'obj_on_a': obj_on_a, 'obj_on_b': obj_on_b, 'obj_on': z_obj_on,
                       'mu_depth': mu_depth, 'logvar_depth': logvar_depth, 'z_depth': z_depth,
                       'cropped_objects': cropped_objects, 'bg_mask': bg_mask,
                       'mu_scale': mu_scale, 'logvar_scale': logvar_scale, 'z_scale': z_scale,
                       'mu_offset': mu_offset, 'logvar_offset': logvar_offset, 'z_offset': z_offset, 'mu_bg': mu_bg,
                       'logvar_bg': logvar_bg, 'z_bg': z_bg, 'z_kp_bg': z_kp_bg}

        return encode_dict

    def decode_all(self, z, z_features, z_bg, obj_on, z_depth=None, noisy=False, z_scale=None):
        # a wrapper function to convert latent particles to an RGB image
        bg = self.bg_module.decode_all(z_bg)
        recenter_bg = bg.mean(dim=(-2, -1), keepdim=True)
        # foreground
        fg_dict = self.fg_module.decode_all(
            z, z_features, obj_on, z_depth=z_depth, noisy=noisy, z_scale=z_scale,
            recenter_bg=recenter_bg
        )
        dec_objects = fg_dict['dec_objects']
        dec_objects_trans = fg_dict['dec_objects_trans']
        alpha_masks = fg_dict['alpha_masks']
        if self.use_fg_derived_bg_mask:
            bg_mask = fg_dict['bg_mask']
        else:
            bg_mask = torch.ones_like(fg_dict['bg_mask'])
        rec = self._compose_bg_fg(bg, dec_objects_trans, bg_mask)
        decoder_out = {'rec': rec, 'dec_objects': dec_objects, 'dec_objects_trans': dec_objects_trans,
                       'bg': bg, 'alpha_masks': alpha_masks}

        return decoder_out

    def forward(self, x, deterministic=False, bg_masks_from_fg=False, x_prior=None, warmup=False, noisy=False,
                train_enc_prior=True):
        if len(x.shape) == 5 and self.use_tracking:
            # tracking
            # x: [batch_size, T, ch, w, h]
            fg_dict = self.fg_sequential_opt(x, deterministic=deterministic, noisy=noisy, warmup=warmup,
                                             train_prior=train_enc_prior, decode=True)
            x = x.view(-1, *x.shape[2:])  # x: [batch_size * T, ch, w, h]
        else:
            # x: [batch_size, ch, w, h]
            fg_dict = self.fg_module(x, deterministic=deterministic, x_prior=x_prior, warmup=warmup, noisy=noisy,
                                     train_prior=train_enc_prior, refinement_iter=True)
        # encoder
        kp_p = fg_dict['kp_p']
        mu = fg_dict['mu']
        logvar = fg_dict['logvar']
        z_base = fg_dict['z_base']
        z = fg_dict['z']
        mu_offset = fg_dict['mu_offset']
        logvar_offset = fg_dict['logvar_offset']
        mu_features = fg_dict['mu_features']
        z_features = fg_dict['z_features']
        logvar_features = fg_dict['logvar_features']
        cropped_objects = fg_dict['cropped_objects_original']
        obj_on_a = fg_dict['obj_on_a']
        obj_on_b = fg_dict['obj_on_b']
        z_obj_on = fg_dict['obj_on']
        mu_depth = fg_dict['mu_depth']
        logvar_depth = fg_dict['logvar_depth']
        z_depth = fg_dict['z_depth']
        mu_scale = fg_dict['mu_scale']
        logvar_scale = fg_dict['logvar_scale']
        z_scale = fg_dict['z_scale']

        # decoder
        if self.use_fg_derived_bg_mask:
            bg_mask = fg_dict['bg_mask']
        else:
            bg_mask = torch.ones_like(fg_dict['bg_mask'])
        dec_objects = fg_dict['dec_objects_original']
        dec_objects_trans = fg_dict['dec_objects']
        alpha_masks = fg_dict['alpha_masks']

        if self.use_fg_derived_bg_mask:
            if bg_masks_from_fg:
                bg_enc_mask = bg_mask
            else:
                bg_enc_mask = self.get_bg_mask_from_particle_glimpses(z, z_obj_on, mask_size=x.shape[-1])
        else:
            bg_enc_mask = None
        bg_dict = self.bg_module(x, bg_enc_mask, deterministic)
        mu_bg = bg_dict['mu_bg']
        logvar_bg = bg_dict['logvar_bg']
        z_bg = bg_dict['z_bg']
        z_kp_bg = bg_dict['z_kp']
        bg = bg_dict['bg_rec']

        # stitch
        rec = self._compose_bg_fg(bg, dec_objects_trans, bg_mask)

        output_dict = {}
        output_dict['kp_p'] = kp_p
        output_dict['rec'] = rec
        output_dict['mu'] = mu
        output_dict['logvar'] = logvar
        output_dict['z'] = z
        output_dict['z_base'] = z_base
        output_dict['z_kp_bg'] = z_kp_bg
        output_dict['mu_offset'] = mu_offset
        output_dict['logvar_offset'] = logvar_offset
        output_dict['mu_features'] = mu_features
        output_dict['logvar_features'] = logvar_features
        output_dict['z_features'] = z_features
        output_dict['bg'] = bg
        output_dict['mu_bg'] = mu_bg
        output_dict['logvar_bg'] = logvar_bg
        output_dict['z_bg'] = z_bg
        # object stuff
        output_dict['cropped_objects_original'] = cropped_objects
        output_dict['obj_on_a'] = obj_on_a
        output_dict['obj_on_b'] = obj_on_b
        output_dict['obj_on'] = z_obj_on
        output_dict['dec_objects_original'] = dec_objects
        output_dict['dec_objects'] = dec_objects_trans
        output_dict['mu_depth'] = mu_depth
        output_dict['logvar_depth'] = logvar_depth
        output_dict['z_depth'] = z_depth
        output_dict['mu_scale'] = mu_scale
        output_dict['logvar_scale'] = logvar_scale
        output_dict['z_scale'] = z_scale
        output_dict['alpha_masks'] = alpha_masks

        return output_dict

    def calc_elbo(self, x, model_output, warmup=False, beta_kl=0.05, beta_rec=1.0, kl_balance=0.001,
                  recon_loss_type="mse", recon_loss_func=None, noisy=False):
        # x: [batch_size, timestep_horizon, ch, h, w]
        # define losses
        kl_loss_func = ChamferLossKL(use_reverse_kl=False)
        if recon_loss_type == "vgg":
            if recon_loss_func is None:
                recon_loss_func = VGGDistance(device=x.device)
        else:
            recon_loss_func = calc_reconstruction_loss

        # unpack output
        mu_p = model_output['kp_p']
        mu = model_output['mu']
        logvar = model_output['logvar']
        z = model_output['z']
        z_base = model_output['z_base']
        mu_offset = model_output['mu_offset']
        logvar_offset = model_output['logvar_offset']
        rec_x = model_output['rec']
        mu_features = model_output['mu_features']
        logvar_features = model_output['logvar_features']
        z_features = model_output['z_features']
        mu_bg = model_output['mu_bg']
        logvar_bg = model_output['logvar_bg']
        z_bg = model_output['z_bg']
        mu_scale = model_output['mu_scale']
        logvar_scale = model_output['logvar_scale']
        z_scale = model_output['z_scale']
        mu_depth = model_output['mu_depth']
        logvar_depth = model_output['logvar_depth']
        z_depth = model_output['z_depth']
        # object stuff
        dec_objects_original = model_output['dec_objects_original']
        cropped_objects_original = model_output['cropped_objects_original']
        obj_on = model_output['obj_on']  # [batch_size, n_kp]
        obj_on_a = model_output['obj_on_a']  # [batch_size, n_kp]
        obj_on_b = model_output['obj_on_b']  # [batch_size, n_kp]
        alpha_masks = model_output['alpha_masks']  # [batch_size, n_kp, 1, h, w]

        batch_size = x.shape[0]
        if len(x.shape) == 5:
            x = x.view(-1, *x.shape[2:])

        # --- reconstruction error --- #
        if dec_objects_original is not None and warmup:
            if recon_loss_type == "vgg":
                _, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                cropped_objects_original = cropped_objects_original.reshape(-1,
                                                                            *cropped_objects_original.shape[2:])
                if cropped_objects_original.shape[-1] < 32:
                    cropped_objects_original = F.interpolate(cropped_objects_original, size=32, mode='bilinear',
                                                             align_corners=False)
                    dec_objects_rgb = F.interpolate(dec_objects_rgb, size=32, mode='bilinear',
                                                    align_corners=False)
                loss_rec_obj = recon_loss_func(cropped_objects_original, dec_objects_rgb, reduction="mean")

            else:
                _, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                cropped_objects_original = cropped_objects_original.clone().reshape(-1,
                                                                                    *cropped_objects_original.shape[
                                                                                     2:])
                loss_rec_obj = calc_reconstruction_loss(cropped_objects_original, dec_objects_rgb,
                                                        loss_type='mse', reduction='mean')
            loss_rec = loss_rec_obj + (0 * rec_x).mean()  # + (0 * rec_x).mean() for distributed training
            psnr = torch.tensor(0.0, dtype=torch.float, device=x.device)
        else:
            if recon_loss_type == "vgg":
                loss_rec = recon_loss_func(x, rec_x, reduction="mean")
            else:
                loss_rec = calc_reconstruction_loss(x, rec_x, loss_type='mse', reduction='mean')

            with torch.no_grad():
                psnr = -10 * torch.log10(F.mse_loss(rec_x, x))
        # --- end reconstruction error --- #

        # --- define priors --- #
        warmup_logvar = torch.log(torch.tensor(0.1 ** 2))
        logvar_kp = self.logvar_kp.expand_as(mu_p)
        logvar_offset_p = warmup_logvar if (warmup or noisy) else self.logvar_offset_p
        logvar_scale_p = warmup_logvar if (warmup or noisy) else self.logvar_scale_p
        # encourage objects to be 'on' during warmup
        obj_on_a_prior = torch.tensor(0.2, device=obj_on_a.device) if (warmup or noisy) else self.obj_on_a_p
        obj_on_b_prior = torch.tensor(0.1, device=obj_on_b.device) if (warmup or noisy) else self.obj_on_b_p
        # as the scale is sigmoid-activated, we want the mean to be the inverse of the sigmoid of the glimpse size
        mu_scale_prior = self.mu_scale_prior

        # --- end priors --- #

        # kl-divergence and priors
        mu_prior = mu_p
        logvar_prior = logvar_kp
        mu_post = mu
        logvar_post = torch.zeros_like(logvar)
        loss_kl_kp_base = kl_loss_func(mu_preds=mu_post, logvar_preds=logvar_post, mu_gts=mu_prior,
                                       logvar_gts=logvar_prior)
        loss_kl_kp_base = loss_kl_kp_base.mean()
        loss_kl_kp_offset = calc_kl(logvar_offset.view(-1, logvar_offset.shape[-1]),
                                    mu_offset.view(-1, mu_offset.shape[-1]), logvar_o=logvar_offset_p,
                                    reduce='none')
        loss_kl_kp_offset = (loss_kl_kp_offset.view(-1, self.n_kp_enc)).sum(-1).mean()
        loss_kl_kp = 0.5 * kl_balance * loss_kl_kp_base + loss_kl_kp_offset

        # depth
        loss_kl_depth = calc_kl(logvar_depth.view(-1, logvar_depth.shape[-1]),
                                mu_depth.view(-1, mu_depth.shape[-1]), reduce='none')
        loss_kl_depth = (loss_kl_depth.view(-1, self.n_kp_enc)).sum(-1).mean()
        if not self.use_depth:
            loss_kl_depth = torch.zeros((), device=x.device)

        # scale
        # assume sigmoid activation on z_scale
        loss_kl_scale = calc_kl(logvar_scale.view(-1, logvar_scale.shape[-1]),
                                mu_scale.view(-1, mu_scale.shape[-1]), mu_o=mu_scale_prior, logvar_o=logvar_scale_p,
                                reduce='none')

        loss_kl_scale = (loss_kl_scale.view(-1, self.n_kp_enc)).sum(-1).mean()
        if not self.use_scale:
            loss_kl_scale = torch.zeros((), device=x.device)

        # obj_on
        loss_kl_obj_on = calc_kl_beta_dist(obj_on_a, obj_on_b,
                                           obj_on_a_prior,
                                           obj_on_b_prior).sum(-1)
        loss_kl_obj_on = loss_kl_obj_on.mean()
        obj_on_l1 = torch.abs(obj_on).sum(-1).mean()
        if not self.use_transparency:
            loss_kl_obj_on = torch.zeros((), device=x.device)

        # features
        loss_kl_feat = calc_kl(logvar_features.view(-1, logvar_features.shape[-1]),
                               mu_features.view(-1, mu_features.shape[-1]), reduce='none')
        loss_kl_feat_obj = loss_kl_feat.view(-1, self.n_kp_enc)
        loss_kl_feat_obj = loss_kl_feat_obj.sum(-1).mean()

        loss_kl_feat_bg = calc_kl(logvar_bg.view(-1, logvar_bg.shape[-1]),
                                  mu_bg.view(-1, mu_bg.shape[-1]), reduce='none')
        loss_kl_feat_bg = loss_kl_feat_bg.mean()
        loss_kl_feat = loss_kl_feat_obj + loss_kl_feat_bg

        loss_kl = loss_kl_kp + loss_kl_scale + loss_kl_obj_on + kl_balance * (loss_kl_feat + loss_kl_depth)

        loss = beta_rec * loss_rec + beta_kl * loss_kl
        if recon_loss_type == "vgg":
            loss = 1e-3 * loss
        loss_dict = {'loss': loss, 'psnr': psnr.detach(), 'kl': loss_kl, 'loss_rec': loss_rec,
                     'obj_on_l1': obj_on_l1, 'loss_kl_kp': loss_kl_kp, 'loss_kl_feat': loss_kl_feat,
                     'loss_kl_obj_on': loss_kl_obj_on, 'loss_kl_scale': loss_kl_scale, 'loss_kl_depth': loss_kl_depth}
        return loss_dict

    def lerp(self, other, betta):
        # weight interpolation for ema - not used in the paper
        if hasattr(other, 'module'):
            other = other.module
        with torch.no_grad():
            params = self.parameters()
            other_param = other.parameters()
            for p, p_other in zip(params, other_param):
                p.data.lerp_(p_other.data, 1.0 - betta)


# video deep latent particles - deep dynamic latent particles (ddlp)
class ObjectDynamicsDLP(nn.Module):
    def __init__(self, cdim=3, enc_channels=(16, 16, 32), prior_channels=(16, 16, 32), image_size=64, n_kp=1,
                 pad_mode='replicate', sigma=1.0, dropout=0.0,
                 patch_size=16, n_kp_enc=20, n_kp_prior=20, learned_feature_dim=16, bg_learned_feature_dim=None,
                 kp_range=(-1, 1), kp_activation="tanh", anchor_s=0.25, predict_delta=True,
                 timestep_horizon=10, num_static_frames=4,
                 enable_enc_attn=False, use_correlation_heatmaps=True,
                 use_resblock=False, scale_std=0.3, offset_std=0.2, obj_on_alpha=0.1, obj_on_beta=0.1, pint_layers=6,
                 pint_heads=8, pint_dim=256, filtering_heuristic='variance', use_depth=True,
                 use_transparency=True, use_scale=True, fixed_scale_value=None, use_recentering=False,
                 recenter_update_position=True,
                 use_fg_derived_bg_mask=True, use_sequence_shared_bg=False, use_additive_composition=False,
                 composition_mode="legacy_depth", content_mode="framewise_debug",
                 background_mode=None,
                 scale_mode="framewise_debug", scale_decode_mode="spatial_transform_only",
                 scale_moment_factor=None, scale_moment_eps=1e-6,
                 scale_moment_detach=True,
                 scale_min=None, scale_max=None,
                 use_fixed_background=False, fixed_bg_value=1.0, learn_fixed_background=True,
                 learn_fixed_RGB_background=False, proposal_selection_method=None,
                 prior_proposal_selection_method=None,
                 proposal_nms_iou_thresh=0.1, proposal_nms_box_size_px=None,
                 proposal_soft_tau=0.1, proposal_soft_sinkhorn_iters=5,
                 proposal_entmax_alpha=1.5, proposal_entmax_tau=0.1,
                 proposal_soft_nms_gamma=4.0, proposal_soft_nms_sigma_px=12.0,
                 proposal_slot_attention_iters=3, proposal_slot_attention_dim=64,
                 proposal_slot_attention_tau=1.0,
                 proposal_slot_attention_use_position=True,
                 proposal_slot_attention_use_variance=True,
                 proposal_slot_attention_use_score=True,
                 recenter_weight_mode="alpha", proposal_type="patch",
                 n_proposal_candidates=None,
                 proposal_heatmap_temperature=1.0, proposal_backbone="dilated_fcn",
                 proposal_scale_head_init=None,
                 proposal_scale_residual_init=None,
                 proposal_entropy_loss_weight=0.0, proposal_diversity_loss_weight=0.0,
                 proposal_mask_activation="softplus", proposal_min_mass=1e-3,
                 proposal_min_mass_loss_weight=0.0, proposal_area_loss_weight=0.0,
                 proposal_overlap_loss_weight=0.0,
                 dynamics_prior_type="legacy",
                 dynamics_temporal_relative_bias=True,
                 dynamics_particle_index_bias=False,
                 dynamics_relation_dim=64,
                 dynamics_max_delta=1.0,
                 dynamics_pair_bias_hidden_dim=64,
                 dynamics_pair_bias_symmetric=True,
                 dynamics_pair_bias_max_abs=1.0,
                 dynamics_pair_bias_directional_max_abs=1.0,
                 dynamics_pair_bias_num_layers=2,
                 dynamics_pair_bias_detach_static=True,
                 dynamics_pair_bias_content_norm="layernorm",
                 posterior_position_mode="legacy",
                 posterior_logvar_parameterization="unbounded",
                 posterior_std_min_px=0.1,
                 posterior_std_init_px=0.5,
                 posterior_std_max_px=4.0,
                 tracking_position_source="sample",
                 dataset_name=None,
                 position_prior_type=None,
                 dynamics_dt=1.0,
                 dynamics_relation_aggregation="gated_sum",
                 dynamics_acceleration_bound_enabled=False,
                 dynamics_max_acceleration_px=1.0,
                 dynamics_environment_enabled=True,
                 dynamics_environment_grid_size=8,
                 velocity_smoother_type="none",
                 velocity_smoother_mode="residual",
                 velocity_smoother_d_model=64,
                 velocity_smoother_d_state=64,
                 velocity_smoother_n_layers=1,
                 velocity_smoother_dropout=0.0,
                 velocity_smoother_residual_init=0.0,
                 velocity_smoother_fir_window=3,
                 collision_transition_mode="velocity_increment",
                 collision_bounded_residual_use_eta=True,
                 collision_bounded_residual_eta_mode="learned_global",
                 collision_bounded_residual_eta_min_px=0.0,
                 collision_bounded_residual_eta_max_px=3.0,
                 collision_bounded_residual_eta_init_px=1.0,
                 collision_use_scale_features=True,
                 collision_use_content_features=True,
                 collision_use_velocity_features=True,
                 position_bound_loss_weight=0.0,
                 attribute_prior_type="static_broadcast",
                 attribute_dynamics_history_length=None):
        super(ObjectDynamicsDLP, self).__init__()
        """
        cdim: channels of the input image (3...)
        enc_channels: channels for the posterior CNN (takes in the whole image)
        prior_channels: channels for prior CNN (takes in patches)
        n_kp: number of kp to extract from ***each (!) patch***
        n_kp_prior: number of kp to filter from the set of prior kp (of size n_kp x num_patches)
        n_kp_enc: number of posterior kp to be learned (this is the actual number of kp that will be learnt)
        pad_mode: padding for the CNNs, 'zeros' or  'replicate' (default)
        sigma: the prior std of the KP
        dropout: dropout for the CNNs. ***We don't use it though...***
        patch_size: patch size for the prior KP proposals network (not to be confused with the glimpse size)
        kp_range: the range of keypoints, can be [-1, 1] (default) or [0,1]
        learned_feature_dim: the latent visual features dimensions extracted from glimpses.
        bg_learned_feature_dim: the latent visual features dimensions extracted from masked bg. None -> =learned_feature_dim
        kp_activation: the type of activation to apply on the keypoints: "tanh" for kp_range [-1, 1], "sigmoid" for [0, 1]
        anchor_s: defines the glimpse size as a ratio of image_size (e.g., 0.25 for image_size=128 -> glimpse_size=32)
        scale_std: prior std for the scale
        offset_std: prior std for the offset
        obj_on_alpha: prior alpha (Beta distribution) for obj_on
        obj_on_beta: prior beta (Beta distribution) for obj_on
        pint_layers: number of transformer layers in the dynamics module
        pint_heads: number of transformer heads in the dynamics module
        enable_enc_attn: enable attention between patches in the particle encoder
        use_correlation_heatmaps: use correlation heatmaps for tracking
        filtering_heuristic: filtering heuristic to filter prior keypoints,['distance', 'variance', 'random', 'none']
        """
        self.image_size = image_size
        self.sigma = sigma
        self.dropout = dropout
        self.kp_range = kp_range
        self.num_patches = int((image_size // patch_size) ** 2)
        self.n_kp = n_kp
        self.n_kp_total = self.n_kp * self.num_patches
        self.n_kp_prior = min(self.n_kp_total, n_kp_prior)
        self.n_kp_enc = n_kp_enc
        self.kp_activation = kp_activation
        self.patch_size = patch_size
        self.features_dim = int(image_size // (2 ** (len(enc_channels) - 1)))
        self.learned_feature_dim = learned_feature_dim
        assert learned_feature_dim > 0, "learned_feature_dim must be greater than 0"
        self.bg_learned_feature_dim = learned_feature_dim if bg_learned_feature_dim is None else bg_learned_feature_dim
        assert self.bg_learned_feature_dim > 0, "bg_learned_feature_dim must be greater than 0"
        self.anchor_s = anchor_s
        self.use_depth = use_depth
        self.use_transparency = use_transparency
        self.use_scale = use_scale
        self.use_recentering = use_recentering
        self.recenter_update_position = bool(recenter_update_position)
        self.recenter_weight_mode = _canonical_recenter_weight_mode(recenter_weight_mode)
        self.use_fg_derived_bg_mask = use_fg_derived_bg_mask
        self.use_sequence_shared_bg = use_sequence_shared_bg
        self.background_mode = (
            "sequence_mean"
            if background_mode is None and use_sequence_shared_bg
            else (
                "framewise_debug"
                if background_mode is None
                else str(background_mode).strip().lower()
            )
        )
        if self.background_mode not in {
            "framewise_debug",
            "sequence_mean",
            "burnin_mean",
            "first_frame",
        }:
            raise ValueError(
                f"Unknown background_mode: {background_mode}"
            )
        self.use_additive_composition = use_additive_composition
        self.composition_mode = _canonical_composition_mode(composition_mode)
        self.content_mode = str(content_mode).strip().lower()
        self.scale_mode = _canonical_scale_mode(scale_mode)
        self.scale_decode_mode = _canonical_scale_decode_mode(scale_decode_mode)
        self.scale_moment_factor = (
            float(np.sqrt(2.0)) if scale_moment_factor is None else float(scale_moment_factor)
        )
        if self.scale_moment_factor <= 0.0:
            raise ValueError("scale_moment_factor must be positive")
        self.scale_moment_eps = float(scale_moment_eps)
        if self.scale_moment_eps <= 0.0:
            raise ValueError("scale_moment_eps must be positive")
        self.scale_moment_detach = bool(scale_moment_detach)
        self.scale_min, self.scale_max = validate_scale_bounds(scale_min, scale_max)
        self.use_fixed_background = use_fixed_background
        self.fixed_bg_value = float(fixed_bg_value)
        self.learn_fixed_background = bool(learn_fixed_background)
        self.learn_fixed_RGB_background = bool(learn_fixed_RGB_background)
        self.proposal_type = normalize_proposal_type(proposal_type)
        self.proposal_scale_head_enabled = _scale_mode_uses_proposal_head(
            self.scale_mode
        )
        if self.proposal_scale_head_enabled and self.proposal_type != "full_image_heatmap":
            raise ValueError(
                "proposal-head scale modes "
                "currently requires proposal_type='full_image_heatmap'."
            )
        proposal_scale_head_init = (
            self.anchor_s if proposal_scale_head_init is None
            else float(proposal_scale_head_init)
        )
        self.proposal_scale_head_init = float(proposal_scale_head_init)
        self.proposal_scale_residual_init = (
            None
            if proposal_scale_residual_init is None
            else float(proposal_scale_residual_init)
        )
        self.proposal_scale_init_logit = norm_scale_to_logits(
            self.proposal_scale_head_init, self.scale_min, self.scale_max
        )
        self.proposal_selection_method = normalize_proposal_selection_method(proposal_selection_method)
        self.prior_proposal_selection_method = normalize_proposal_selection_method(
            prior_proposal_selection_method
        )
        self.n_proposal_candidates = (
            n_kp_enc if n_proposal_candidates is None else int(n_proposal_candidates)
        )
        if self.proposal_type != "patch" and self.n_proposal_candidates < self.n_kp_enc:
            raise ValueError(
                "n_proposal_candidates must be >= n_kp_enc for full-image proposal modules. "
                f"Got n_proposal_candidates={self.n_proposal_candidates}, n_kp_enc={self.n_kp_enc}."
            )
        self.proposal_nms_iou_thresh = float(proposal_nms_iou_thresh)
        self.proposal_nms_box_size_px = (
            int(proposal_nms_box_size_px) if proposal_nms_box_size_px is not None else int(round(anchor_s * image_size))
        )
        self.proposal_soft_tau = float(proposal_soft_tau)
        self.proposal_soft_sinkhorn_iters = int(proposal_soft_sinkhorn_iters)
        self.proposal_entmax_alpha = float(proposal_entmax_alpha)
        self.proposal_entmax_tau = float(proposal_entmax_tau)
        self.proposal_soft_nms_gamma = float(proposal_soft_nms_gamma)
        self.proposal_soft_nms_sigma_px = float(proposal_soft_nms_sigma_px)
        self.proposal_slot_attention_iters = int(proposal_slot_attention_iters)
        self.proposal_slot_attention_dim = int(proposal_slot_attention_dim)
        self.proposal_slot_attention_tau = float(proposal_slot_attention_tau)
        self.proposal_slot_attention_use_position = bool(proposal_slot_attention_use_position)
        self.proposal_slot_attention_use_variance = bool(proposal_slot_attention_use_variance)
        self.proposal_slot_attention_use_score = bool(proposal_slot_attention_use_score)
        self.proposal_var_feature_dim = 3
        self.proposal_heatmap_temperature = float(proposal_heatmap_temperature)
        self.proposal_backbone = str(proposal_backbone).strip().lower()
        self.proposal_entropy_loss_weight = float(proposal_entropy_loss_weight)
        self.proposal_diversity_loss_weight = float(proposal_diversity_loss_weight)
        self.proposal_mask_activation = str(proposal_mask_activation).strip().lower()
        self.proposal_min_mass = float(proposal_min_mass)
        self.proposal_min_mass_loss_weight = float(proposal_min_mass_loss_weight)
        self.proposal_area_loss_weight = float(proposal_area_loss_weight)
        self.proposal_overlap_loss_weight = float(proposal_overlap_loss_weight)
        if self.learn_fixed_background and self.learn_fixed_RGB_background:
            raise ValueError(
                "learn_fixed_background and learn_fixed_RGB_background are mutually exclusive. "
                "Use learn_fixed_background=True for a learnable full-frame tensor, or "
                "learn_fixed_RGB_background=True for a learnable RGB vector."
            )
        self.obj_patch_size = np.round(anchor_s * (image_size - 1)).astype(int)
        # print(f'object patch size: {self.obj_patch_size}')
        self.enable_enc_attn = enable_enc_attn
        self.use_correlation_heatmpas = use_correlation_heatmaps
        self.cdim = cdim
        self.timestep_horizon = timestep_horizon
        self.num_static_frames = int(num_static_frames)
        if self.num_static_frames < 1:
            raise ValueError("num_static_frames must be positive")
        self.predict_delta = predict_delta
        self.use_resblock = use_resblock
        self.pint_layers = pint_layers
        self.pint_heads = pint_heads
        self.pint_dim = pint_dim
        requested_position_prior = (
            dynamics_prior_type
            if position_prior_type is None
            else position_prior_type
        )
        self.dataset_name = dataset_name
        self.dynamics_prior_type = _canonical_dynamics_prior_type(
            requested_position_prior, dataset_name
        )
        self.position_prior_type = self.dynamics_prior_type
        self.dynamics_dt = float(dynamics_dt)
        self.dynamics_relation_aggregation = str(
            dynamics_relation_aggregation
        ).strip().lower()
        self.dynamics_acceleration_bound_enabled = bool(
            dynamics_acceleration_bound_enabled
        )
        self.dynamics_max_acceleration_px = float(
            dynamics_max_acceleration_px
        )
        self.dynamics_environment_enabled = bool(
            dynamics_environment_enabled
        )
        self.dynamics_environment_grid_size = int(
            dynamics_environment_grid_size
        )
        self.position_bound_loss_weight = float(
            position_bound_loss_weight
        )
        self.attribute_prior_type = normalize_attribute_prior_type(
            attribute_prior_type
        )
        self.attribute_dynamics_history_length = (
            int(timestep_horizon)
            if attribute_dynamics_history_length is None
            else int(attribute_dynamics_history_length)
        )
        if self.attribute_dynamics_history_length not in {
            1,
            int(timestep_horizon),
        }:
            raise ValueError(
                "attribute_dynamics_history_length must be 1 or "
                f"timestep_horizon={timestep_horizon}"
            )
        self.dynamics_temporal_relative_bias = bool(
            dynamics_temporal_relative_bias
        )
        self.dynamics_particle_index_bias = bool(
            dynamics_particle_index_bias
        )
        if (
            self.dynamics_prior_type == "generic_relational_v2"
            and self.dynamics_particle_index_bias
        ):
            raise ValueError("v2_mode_b forbids particle-index attention bias")
        self.dynamics_relation_dim = int(dynamics_relation_dim)
        self.dynamics_max_delta = float(dynamics_max_delta)
        self.dynamics_pair_bias_hidden_dim = int(
            dynamics_pair_bias_hidden_dim
        )
        self.dynamics_pair_bias_symmetric = bool(
            dynamics_pair_bias_symmetric
        )
        self.dynamics_pair_bias_max_abs = float(
            dynamics_pair_bias_max_abs
        )
        self.dynamics_pair_bias_directional_max_abs = float(
            dynamics_pair_bias_directional_max_abs
        )
        self.dynamics_pair_bias_num_layers = int(
            dynamics_pair_bias_num_layers
        )
        self.dynamics_pair_bias_detach_static = bool(
            dynamics_pair_bias_detach_static
        )
        self.dynamics_pair_bias_content_norm = str(
            dynamics_pair_bias_content_norm
        )
        self.posterior_position_mode = _canonical_posterior_position_mode(
            posterior_position_mode
        )
        self.posterior_logvar_parameterization = str(
            posterior_logvar_parameterization
        ).strip().lower()
        self.posterior_std_min_px = float(posterior_std_min_px)
        self.posterior_std_init_px = float(posterior_std_init_px)
        self.posterior_std_max_px = float(posterior_std_max_px)
        self.tracking_position_source = str(
            tracking_position_source
        ).strip().lower()
        if self.tracking_position_source not in {"sample", "posterior_mean"}:
            raise ValueError(
                "tracking_position_source must be 'sample' or 'posterior_mean'"
            )
        assert filtering_heuristic in ['distance', 'variance',
                                       'random', 'none'], f'unknown filtering heuristic: {filtering_heuristic}'
        self.filtering_heuristic = filtering_heuristic

        # priors
        self.register_buffer('logvar_kp', torch.log(torch.tensor(sigma ** 2)))
        self.register_buffer('mu_scale_prior',
                             torch.tensor(
                                 norm_scale_to_logits(
                                     0.75 * self.anchor_s, self.scale_min, self.scale_max
                                 )
                             ))
        self.register_buffer('logvar_scale_p', torch.log(torch.tensor(scale_std ** 2)))
        self.register_buffer('logvar_offset_p', torch.log(torch.tensor(offset_std ** 2)))
        self.register_buffer('obj_on_a_p', torch.tensor(obj_on_alpha))
        self.register_buffer('obj_on_b_p', torch.tensor(obj_on_beta))

        # foreground module
        self.fg_module = FgDLP(cdim=cdim, enc_channels=enc_channels, prior_channels=prior_channels,
                               image_size=image_size, n_kp=n_kp, pad_mode=pad_mode,
                               sigma=sigma, dropout=dropout, patch_size=patch_size, n_kp_enc=n_kp_enc,
                               n_kp_prior=n_kp_prior, learned_feature_dim=learned_feature_dim, kp_range=kp_range,
                               kp_activation=kp_activation, anchor_s=anchor_s,
                               use_resblock=self.use_resblock, use_correlation_heatmaps=use_correlation_heatmaps,
                               enable_enc_attn=self.enable_enc_attn, filtering_heuristic=filtering_heuristic,
                               use_depth=use_depth, use_transparency=use_transparency, use_scale=use_scale,
                               fixed_scale_value=fixed_scale_value, use_recentering=use_recentering,
                               recenter_update_position=self.recenter_update_position,
                               composition_mode=self.composition_mode,
                               recenter_weight_mode=self.recenter_weight_mode,
                               proposal_type=self.proposal_type,
                               n_proposal_candidates=self.n_proposal_candidates,
                               proposal_heatmap_temperature=self.proposal_heatmap_temperature,
                               proposal_backbone=self.proposal_backbone,
                               proposal_mask_activation=self.proposal_mask_activation,
                               proposal_min_mass=self.proposal_min_mass,
                               proposal_scale_head=self.proposal_scale_head_enabled,
                               proposal_scale_init_logit=self.proposal_scale_init_logit,
                               scale_min=self.scale_min,
                               scale_max=self.scale_max,
                               posterior_logvar_parameterization=self.posterior_logvar_parameterization,
                               posterior_std_min_px=self.posterior_std_min_px,
                               posterior_std_init_px=self.posterior_std_init_px,
                               posterior_std_max_px=self.posterior_std_max_px)
        if self.proposal_scale_residual_init is not None:
            self.fg_module.particle_attribute_enc.reset_scale_mean_outputs(
                self.proposal_scale_residual_init
            )
        self.proposal_slot_attention = None
        if self.proposal_selection_method in SLOT_ATTENTION_METHODS:
            slot_feature_dim = self._proposal_slot_feature_dim()
            self.proposal_slot_attention = ProposalSlotAttention(
                input_dim=slot_feature_dim,
                n_slots=self.n_kp_enc,
                slot_dim=self.proposal_slot_attention_dim,
                iters=self.proposal_slot_attention_iters,
                tau=self.proposal_slot_attention_tau,
            )
        # background module
        self.bg_module = BgDLP(cdim=cdim, enc_channels=enc_channels, image_size=image_size, pad_mode=pad_mode,
                               dropout=dropout, learned_feature_dim=self.bg_learned_feature_dim, n_kp_enc=n_kp_enc,
                               use_resblock=self.use_resblock)
        fixed_bg_tensor = torch.full((1, cdim, image_size, image_size), self.fixed_bg_value, dtype=torch.float32)
        fixed_bg_rgb = torch.full((1, cdim, 1, 1), self.fixed_bg_value, dtype=torch.float32)
        if self.learn_fixed_RGB_background:
            self.fixed_background_rgb = nn.Parameter(fixed_bg_rgb)
            self.register_buffer("fixed_background", fixed_bg_tensor)
        elif self.learn_fixed_background:
            self.fixed_background = nn.Parameter(fixed_bg_tensor)
        else:
            self.register_buffer("fixed_background", fixed_bg_tensor)

        # dynamics module
        max_particles = n_kp_enc + 1  # particle positional bias, +1 for the bg particle
        pint_inner_dim = self.pint_dim
        self.dyn_module = DynamicsDLP(learned_feature_dim, self.bg_learned_feature_dim, hidden_dim=pint_inner_dim,
                                      projection_dim=pint_inner_dim,
                                      n_head=self.pint_heads, n_layer=self.pint_layers, block_size=timestep_horizon,
                                      kp_activation=kp_activation, predict_delta=self.predict_delta, max_delta=1.0,
                                      positional_bias=True, max_particles=max_particles, use_depth=use_depth,
                                      use_transparency=use_transparency, use_scale=use_scale,
                                      fixed_scale_value=fixed_scale_value)
        self.position_dyn_module, resolved_prior_type = build_position_prior(
            self.dynamics_prior_type,
            dataset_name=self.dataset_name,
            block_size=timestep_horizon,
            relation_dim=self.dynamics_relation_dim,
            edge_dim=self.dynamics_relation_dim,
            hidden_dim=self.pint_dim,
            n_head=self.pint_heads,
            n_layer=self.pint_layers,
            dropout=dropout,
            temporal_relative_bias=self.dynamics_temporal_relative_bias,
            particle_index_bias=self.dynamics_particle_index_bias,
            max_delta=self.dynamics_max_delta,
            image_size=self.image_size,
            std_min_px=self.posterior_std_min_px,
            std_init_px=self.posterior_std_init_px,
            std_max_px=self.posterior_std_max_px,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
            pair_bias_hidden_dim=self.dynamics_pair_bias_hidden_dim,
            pair_bias_symmetric=self.dynamics_pair_bias_symmetric,
            pair_bias_max_abs=self.dynamics_pair_bias_max_abs,
            pair_bias_directional_max_abs=(
                self.dynamics_pair_bias_directional_max_abs
            ),
            pair_bias_num_layers=self.dynamics_pair_bias_num_layers,
            pair_bias_detach_static=(
                self.dynamics_pair_bias_detach_static
            ),
            pair_bias_content_norm=(
                self.dynamics_pair_bias_content_norm
            ),
            aggregation=self.dynamics_relation_aggregation,
            dt=self.dynamics_dt,
            content_dim=self.learned_feature_dim,
            acceleration_bound_enabled=(
                self.dynamics_acceleration_bound_enabled
            ),
            max_acceleration_px=self.dynamics_max_acceleration_px,
            fixed_scale_value=(
                self.anchor_s
                if fixed_scale_value is None
                else fixed_scale_value
            ),
            environment_enabled=self.dynamics_environment_enabled,
            environment_grid_size=self.dynamics_environment_grid_size,
            cdim=self.cdim,
            velocity_smoother_type=velocity_smoother_type,
            velocity_smoother_mode=velocity_smoother_mode,
            velocity_smoother_d_model=velocity_smoother_d_model,
            velocity_smoother_d_state=velocity_smoother_d_state,
            velocity_smoother_n_layers=velocity_smoother_n_layers,
            velocity_smoother_dropout=velocity_smoother_dropout,
            velocity_smoother_residual_init=velocity_smoother_residual_init,
            velocity_smoother_fir_window=velocity_smoother_fir_window,
            collision_transition_mode=collision_transition_mode,
            collision_bounded_residual_use_eta=(
                collision_bounded_residual_use_eta
            ),
            collision_bounded_residual_eta_mode=(
                collision_bounded_residual_eta_mode
            ),
            collision_bounded_residual_eta_min_px=(
                collision_bounded_residual_eta_min_px
            ),
            collision_bounded_residual_eta_max_px=(
                collision_bounded_residual_eta_max_px
            ),
            collision_bounded_residual_eta_init_px=(
                collision_bounded_residual_eta_init_px
            ),
            collision_use_scale_features=(
                collision_use_scale_features
            ),
            collision_use_content_features=(
                collision_use_content_features
            ),
            collision_use_velocity_features=(
                collision_use_velocity_features
            ),
        )
        self.dynamics_prior_type = resolved_prior_type
        self.position_prior_type = resolved_prior_type
        self.uses_factorized_position_prior = (
            self.position_dyn_module is not None
        )
        self.attribute_dyn_module = None
        if (
            self.uses_factorized_position_prior
            and self.attribute_prior_type != "static_broadcast"
        ):
            self.attribute_dyn_module = AttributeDynamicsDLP(
                learned_feature_dim,
                self.bg_learned_feature_dim,
                hidden_dim=pint_inner_dim,
                projection_dim=pint_inner_dim,
                mode=self.attribute_prior_type,
                n_head=self.pint_heads,
                n_layer=self.pint_layers,
                history_length=self.attribute_dynamics_history_length,
                block_size=timestep_horizon,
                dropout=dropout,
                positional_bias=True,
                max_particles=max_particles,
                use_depth=use_depth,
                use_transparency=use_transparency,
                use_scale=use_scale,
                fixed_scale_value=fixed_scale_value,
            )
        self.init_weights()

    def set_proposal_freeze(self, *, freeze=True, target="full"):
        """Freeze or unfreeze proposal-branch parameters.

        ``target="heatmap"`` freezes only the keypoint/center proposal
        branch.  For ``FullImageHeatmapProposal`` this is ``proposal_module.net``
        and leaves ``proposal_module.scale_net`` trainable, which is useful for
        testing whether proposal centers should be stabilized while the
        proposal-local scale head keeps adapting.

        ``target="full"`` freezes the entire proposal module, including the
        proposal-local/global scale head when present.
        """
        target = str(target).strip().lower()
        aliases = {
            "all": "full",
            "proposal": "full",
            "full_proposal": "full",
            "keypoint": "heatmap",
            "keypoints": "heatmap",
            "position": "heatmap",
            "positions": "heatmap",
            "center": "heatmap",
            "centers": "heatmap",
            "scale_head": "scale",
        }
        target = aliases.get(target, target)
        if target not in {"full", "heatmap", "scale"}:
            raise ValueError(
                "proposal freeze target must be one of "
                "{'full', 'heatmap', 'scale'}, got "
                f"{target!r}"
            )

        proposal_module = getattr(self.fg_module, "proposal_module", None)
        if proposal_module is None:
            return {
                "applied": False,
                "reason": "no_proposal_module",
                "target": target,
                "frozen": bool(freeze),
                "num_parameters": 0,
                "num_tensors": 0,
            }

        if target == "full":
            modules = [proposal_module]
        elif target == "heatmap":
            if not hasattr(proposal_module, "net"):
                raise ValueError(
                    "proposal_freeze_target='heatmap' requires a proposal "
                    "module with a .net keypoint branch"
                )
            modules = [proposal_module.net]
        else:
            scale_net = getattr(proposal_module, "scale_net", None)
            if scale_net is None:
                return {
                    "applied": False,
                    "reason": "no_scale_net",
                    "target": target,
                    "frozen": bool(freeze),
                    "num_parameters": 0,
                    "num_tensors": 0,
                }
            modules = [scale_net]

        seen = set()
        num_parameters = 0
        num_tensors = 0
        for module in modules:
            for param in module.parameters():
                if id(param) in seen:
                    continue
                seen.add(id(param))
                param.requires_grad = not bool(freeze)
                num_parameters += int(param.numel())
                num_tensors += 1

        return {
            "applied": True,
            "reason": None,
            "target": target,
            "frozen": bool(freeze),
            "num_parameters": num_parameters,
            "num_tensors": num_tensors,
        }

    def get_parameters(self, prior=True, encoder=True, decoder=True, dynamics=True):
        parameters = []
        parameters.extend(self.fg_module.get_parameters(prior, encoder, decoder))
        if not self.use_fixed_background:
            parameters.extend(self.bg_module.get_parameters(prior, encoder, decoder))
        elif self.learn_fixed_RGB_background:
            parameters.append(self.fixed_background_rgb)
        elif isinstance(self.fixed_background, nn.Parameter):
            parameters.append(self.fixed_background)
        if prior and self.proposal_slot_attention is not None:
            parameters.extend(self.proposal_slot_attention.parameters())
        if dynamics:
            if self.uses_factorized_position_prior:
                parameters.extend(self.position_dyn_module.parameters())
                if self.attribute_dyn_module is not None:
                    parameters.extend(self.attribute_dyn_module.parameters())
            else:
                parameters.extend(self.dyn_module.parameters())
        return parameters

    def reset_position_logvar_outputs(self):
        self.fg_module.reset_position_logvar_outputs()

    def _sample_position_for_frame(self, frame_idx, deterministic, num_static_frames):
        if deterministic:
            return False
        if self.posterior_position_mode == "stochastic_conditional":
            return int(frame_idx) >= int(num_static_frames)
        return True

    def _use_mean_tracking(self):
        return self.tracking_position_source == "posterior_mean"

    def set_require_grad(self, prior_value=True, enc_value=True, dec_value=True):
        self.fg_module.set_require_grad(prior_value, enc_value, dec_value)
        if not self.use_fixed_background:
            self.bg_module.set_require_grad(prior_value, enc_value, dec_value)
        elif self.learn_fixed_RGB_background:
            self.fixed_background_rgb.requires_grad = dec_value
        elif isinstance(self.fixed_background, nn.Parameter):
            self.fixed_background.requires_grad = dec_value
        if self.proposal_slot_attention is not None:
            for param in self.proposal_slot_attention.parameters():
                param.requires_grad = prior_value

    def init_weights(self):
        self.fg_module.init_weights()
        self.bg_module.init_weights()

    def _expand_fixed_background(self, batch_size, device=None, dtype=None):
        bg = self.fixed_background_rgb if self.learn_fixed_RGB_background else self.fixed_background
        if device is not None:
            bg = bg.to(device=device)
        if dtype is not None:
            bg = bg.to(dtype=dtype)
        return bg.expand(batch_size, -1, self.image_size, self.image_size)

    def _encode_background(self, x, bg_enc_mask, deterministic):
        if self.use_fixed_background:
            bs = x.shape[0]
            zeros = torch.zeros(bs, self.bg_learned_feature_dim, device=x.device, dtype=x.dtype)
            z_kp = torch.zeros(bs, 1, 2, device=x.device, dtype=x.dtype)
            bg = self._expand_fixed_background(bs, device=x.device, dtype=x.dtype)
            return {"mu_bg": zeros, "logvar_bg": zeros, "z_bg": zeros, "z_kp": z_kp, "bg_rec": bg}
        bg_dict = self.bg_module(x, bg_enc_mask, deterministic)
        return {
            "mu_bg": bg_dict["mu_bg"],
            "logvar_bg": bg_dict["logvar_bg"],
            "z_bg": bg_dict["z_bg"],
            "z_kp": bg_dict["z_kp"],
            "bg_rec": bg_dict["bg_rec"],
        }

    def _decode_background(self, z_bg):
        if self.use_fixed_background:
            return self._expand_fixed_background(z_bg.shape[0], device=z_bg.device, dtype=z_bg.dtype)
        return self.bg_module.decode_all(z_bg)

    def _recenter_background_reference(self, batch_size, device, dtype):
        if self.learn_fixed_RGB_background:
            bg = self.fixed_background_rgb
        elif self.use_fixed_background:
            bg = self.fixed_background.mean(dim=(-2, -1), keepdim=True)
        else:
            return None
        return bg.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1)

    def _shuffle_bg_latents_within_sequence(self, z_bg, batch_size, timestep_horizon):
        """
        Shuffle background latents along time for each sequence independently.
        Input z_bg is flattened as [bs * T, bg_feat_dim].
        """
        if timestep_horizon <= 1:
            return z_bg

        z_bg_seq = z_bg.view(batch_size, timestep_horizon, *z_bg.shape[1:])
        perm = torch.stack(
            [torch.randperm(timestep_horizon, device=z_bg.device) for _ in range(batch_size)],
            dim=0
        )
        gather_idx = perm
        for _ in range(z_bg_seq.dim() - 2):
            gather_idx = gather_idx.unsqueeze(-1)
        gather_idx = gather_idx.expand_as(z_bg_seq)
        z_bg_shuffled = torch.gather(z_bg_seq, dim=1, index=gather_idx)
        return z_bg_shuffled.reshape_as(z_bg)

    def _share_bg_latents_within_sequence(self, z_bg, batch_size, timestep_horizon):
        if timestep_horizon <= 1:
            return z_bg
        z_bg_seq = z_bg.view(batch_size, timestep_horizon, *z_bg.shape[1:])
        z_bg_shared = z_bg_seq.mean(dim=1, keepdim=True).expand_as(z_bg_seq)
        return z_bg_shared.reshape_as(z_bg)

    def _prepare_bg_latents_for_reconstruction(self, z_bg, batch_size, timestep_horizon, apply_bg_shuffle=False):
        if self.background_mode == "sequence_mean":
            return self._share_bg_latents_within_sequence(z_bg, batch_size, timestep_horizon)
        if apply_bg_shuffle:
            return self._shuffle_bg_latents_within_sequence(z_bg, batch_size, timestep_horizon)
        return z_bg

    def _build_decode_background(
        self,
        z_bg,
        batch_size,
        timestep_horizon,
        num_static_frames,
        *,
        apply_bg_shuffle=False,
    ):
        if self.background_mode in {"framewise_debug", "sequence_mean"}:
            prepared = self._prepare_bg_latents_for_reconstruction(
                z_bg,
                batch_size,
                timestep_horizon,
                apply_bg_shuffle=apply_bg_shuffle,
            )
            return prepared, None
        sequence = z_bg.view(
            batch_size, timestep_horizon, *z_bg.shape[1:]
        )
        if self.background_mode == "first_frame":
            static = sequence[:, :1]
        else:
            burnin = max(
                1, min(int(num_static_frames), timestep_horizon)
            )
            static = sequence[:, :burnin].mean(dim=1, keepdim=True)
        prepared = static.expand(
            -1, timestep_horizon, *([-1] * (sequence.ndim - 2))
        )
        return prepared.reshape_as(z_bg), static.squeeze(1)

    def _compose_bg_fg(self, bg, dec_objects_trans, bg_mask):
        if self.composition_mode == "premult_alpha":
            return bg_mask * bg + dec_objects_trans
        if self.use_additive_composition:
            return bg + dec_objects_trans
        if self.use_fg_derived_bg_mask:
            return bg_mask * bg + dec_objects_trans
        # If FG-derived masks are disabled and additive is off, fall back to additive compositing.
        return bg + dec_objects_trans

    def _resolve_content_mode(self):
        mode = self.content_mode
        if mode == "framewise":
            mode = "framewise_debug"
        if mode not in {"framewise_debug", "first_frame", "burnin_mean"}:
            mode = "framewise_debug"
        return mode

    def _build_decode_features(self, mu_features, z_features, batch_size, timestep_horizon, num_static_frames):
        mode = self._resolve_content_mode()
        if mode == "framewise_debug":
            return z_features, None
        mu_seq = mu_features.view(batch_size, timestep_horizon, *mu_features.shape[1:])
        if mode == "first_frame":
            c = mu_seq[:, :1]
        else:
            k = max(1, min(int(num_static_frames), timestep_horizon))
            c = mu_seq[:, :k].mean(dim=1, keepdim=True)
        z_static = c.expand(-1, timestep_horizon, -1, -1).reshape_as(z_features)
        return z_static, c.squeeze(1)

    def _resolve_scale_mode(self):
        return _canonical_scale_mode(self.scale_mode)

    def _build_decode_scales(self, mu_scale, z_scale, batch_size, timestep_horizon, num_static_frames):
        mode = self._resolve_scale_mode()
        if (
            (not self.use_scale)
            or mode == "framewise_debug"
            or _scale_mode_uses_proposal_framewise_residual(mode)
        ):
            return z_scale, None
        if mode == "fixed":
            z_fixed = self.fg_module._constant_scale_like(z_scale)
            z_fixed_static = z_fixed.view(batch_size, timestep_horizon, *z_fixed.shape[1:])[:, 0]
            return z_fixed, z_fixed_static

        mu_seq = mu_scale.view(batch_size, timestep_horizon, *mu_scale.shape[1:])
        if mode == "first_frame":
            scale_static = mu_seq[:, :1]
        elif mode == "burnin_mean":
            k = max(1, min(int(num_static_frames), timestep_horizon))
            scale_static = mu_seq[:, :k].mean(dim=1, keepdim=True)
        elif _scale_mode_uses_proposal_static_scale(mode):
            # Proposal-derived scale modes overwrite mu_scale with a static
            # burn-in estimate before this point. Keep the first-frame copy to
            # avoid numerical averaging drift.
            scale_static = mu_seq[:, :1]
        else:
            raise RuntimeError(f"Unhandled scale_mode: {mode}")
        z_scale_decode = scale_static.expand(-1, timestep_horizon, -1, -1).reshape_as(z_scale)
        return z_scale_decode, scale_static.squeeze(1)

    def _resolve_static_scale_for_prior(
        self,
        z_scale_decode,
        z_scale_static,
        batch_size,
        timestep_horizon,
        num_static_frames,
    ):
        """Return one static scale-logit tensor shared by prior and decoder."""
        if not self.use_scale:
            return None
        if z_scale_static is not None:
            expected = (batch_size, self.n_kp_enc, 2)
            if tuple(z_scale_static.shape) != expected:
                raise ValueError(
                    "Expected static scale logits with shape "
                    f"{expected}, got {tuple(z_scale_static.shape)}"
                )
            return z_scale_static
        scale_sequence = z_scale_decode.view(
            batch_size,
            timestep_horizon,
            *z_scale_decode.shape[1:],
        )
        burnin = max(
            1, min(int(num_static_frames), timestep_horizon)
        )
        return scale_sequence[:, :burnin].mean(dim=1)

    def _build_static_foreground_pair_attributes(
        self,
        mu_scale,
        mu_features,
        mu_depth,
        obj_on_a,
        obj_on_b,
        batch_size,
        timestep_horizon,
        num_static_frames,
    ):
        """Build the static c_i used by all-foreground pair biases.

        Every field is derived from posterior means over the burn-in frames.
        Scale, rendered depth importance, and presence are centered in
        ``[-1, 1]``; appearance is layer-normalized per slot.  Background is
        intentionally absent.
        """
        burnin = max(
            1, min(int(num_static_frames), int(timestep_horizon))
        )
        scale_sequence = mu_scale.view(
            batch_size,
            timestep_horizon,
            *mu_scale.shape[1:],
        )[:, :burnin]
        feature_sequence = mu_features.view(
            batch_size,
            timestep_horizon,
            *mu_features.shape[1:],
        )[:, :burnin]
        depth_sequence = mu_depth.view(
            batch_size,
            timestep_horizon,
            *mu_depth.shape[1:],
        )[:, :burnin]
        obj_on_a_sequence = obj_on_a.view(
            batch_size,
            timestep_horizon,
            *obj_on_a.shape[1:],
        )[:, :burnin]
        obj_on_b_sequence = obj_on_b.view(
            batch_size,
            timestep_horizon,
            *obj_on_b.shape[1:],
        )[:, :burnin]

        scale_static = (
            2.0
            * self._scale_norm_from_logits(scale_sequence).mean(dim=1)
            - 1.0
        )
        content_static = feature_sequence.mean(dim=1)
        content_static = F.layer_norm(
            content_static,
            (self.learned_feature_dim,),
        )
        depth_static = (
            2.0 * torch.sigmoid(-depth_sequence).mean(dim=1) - 1.0
        )
        presence_sequence = obj_on_a_sequence / (
            obj_on_a_sequence + obj_on_b_sequence
        ).clamp_min(1e-8)
        presence_static = (
            2.0 * presence_sequence.mean(dim=1) - 1.0
        ).unsqueeze(-1)
        attributes = torch.cat(
            [
                scale_static,
                content_static,
                depth_static,
                presence_static,
            ],
            dim=-1,
        )
        expected = (
            batch_size,
            self.n_kp_enc,
            self.learned_feature_dim + 4,
        )
        if tuple(attributes.shape) != expected:
            raise RuntimeError(
                "All-foreground pair attributes have shape "
                f"{tuple(attributes.shape)}, expected {expected}"
            )
        return attributes

    def _normalize_foreground_pair_attribute_history(
        self,
        scale_logits,
        features,
        depth_logits,
        presence,
    ):
        """Form token-wise c[t,i] without temporal aggregation.

        All inputs are posterior/prior means with shape ``[B,T,K,D]``,
        except presence which may omit its final singleton dimension.
        Background is deliberately excluded from this descriptor.
        """
        if presence.ndim == scale_logits.ndim - 1:
            presence = presence.unsqueeze(-1)
        expected_prefix = tuple(scale_logits.shape[:3])
        values = {
            "features": features,
            "depth logits": depth_logits,
            "presence": presence,
        }
        for name, value in values.items():
            if tuple(value.shape[:3]) != expected_prefix:
                raise ValueError(
                    f"{name} history prefix {tuple(value.shape[:3])} "
                    f"does not match scale prefix {expected_prefix}"
                )
        attributes = torch.cat(
            [
                2.0 * self._scale_norm_from_logits(scale_logits) - 1.0,
                F.layer_norm(features, (self.learned_feature_dim,)),
                2.0 * torch.sigmoid(-depth_logits) - 1.0,
                2.0 * presence - 1.0,
            ],
            dim=-1,
        )
        expected = (
            *expected_prefix,
            self.learned_feature_dim + 4,
        )
        if tuple(attributes.shape) != expected:
            raise RuntimeError(
                "Temporal all-foreground pair attributes have shape "
                f"{tuple(attributes.shape)}, expected {expected}"
            )
        return attributes

    def _build_temporal_foreground_pair_attributes(
        self,
        mu_scale,
        mu_features,
        mu_depth,
        obj_on_a,
        obj_on_b,
        batch_size,
        timestep_horizon,
    ):
        """Build one all-foreground descriptor for every inferred token."""
        def as_sequence(value):
            return value.view(
                batch_size,
                timestep_horizon,
                *value.shape[1:],
            )

        obj_on_a_sequence = as_sequence(obj_on_a)
        obj_on_b_sequence = as_sequence(obj_on_b)
        presence = obj_on_a_sequence / (
            obj_on_a_sequence + obj_on_b_sequence
        ).clamp_min(1e-8)
        return self._normalize_foreground_pair_attribute_history(
            as_sequence(mu_scale),
            as_sequence(mu_features),
            as_sequence(mu_depth),
            presence,
        )

    def _sample_interleaved_temporal_pair_rollout(
        self,
        q,
        scale,
        obj_on,
        depth,
        features,
        background,
        mean_scale,
        mean_presence,
        mean_depth,
        mean_features,
        *,
        steps,
        deterministic,
        environment_tokens,
        position_intervention,
    ):
        """Alternate B++ motion and attribute predictions one step at a time."""
        if self.attribute_dyn_module is None:
            raise RuntimeError(
                "Temporal pair-bias rollout requires an attribute dynamics "
                "module; use attribute_prior_type='all_native'"
            )
        steps = int(steps)
        intervention_start = None
        intervention_scale = None
        intervention_target = None
        if position_intervention is not None:
            intervention_start = int(position_intervention.get("step", 0))
            intervention_scale = float(
                position_intervention["residual_scale"]
            )
            intervention_target = position_intervention["posterior_target"]
            if intervention_target.ndim == 3:
                intervention_target = intervention_target[:, None]
            if intervention_start < 0 or intervention_start >= steps:
                raise ValueError(
                    "Position intervention step must lie within the sampled "
                    f"horizon; got step={intervention_start}, steps={steps}"
                )
            if not 0.0 <= intervention_scale <= 1.0:
                raise ValueError(
                    "Position intervention residual_scale must be in [0,1]; "
                    f"got {intervention_scale}"
                )
            expected_tail = (q.shape[0], q.shape[2], q.shape[3])
            if (
                intervention_target.ndim != 4
                or intervention_target.shape[0] != expected_tail[0]
                or tuple(intervention_target.shape[2:]) != expected_tail[1:]
            ):
                raise ValueError(
                    "Position intervention posterior_target must have shape "
                    f"[{expected_tail[0]},T,{expected_tail[1]},"
                    f"{expected_tail[2]}], got "
                    f"{tuple(intervention_target.shape)}"
                )
            if intervention_start + intervention_target.shape[1] > steps:
                raise ValueError(
                    "Position intervention schedule extends beyond the "
                    f"sampled horizon; start={intervention_start}, "
                    f"targets={intervention_target.shape[1]}, steps={steps}"
                )
            intervention_target = intervention_target.to(
                device=q.device,
                dtype=q.dtype,
            )

        for step in range(steps):
            context_length = min(
                q.shape[1], self.position_dyn_module.block_size
            )
            pair_attributes = (
                self._normalize_foreground_pair_attribute_history(
                    mean_scale[:, -context_length:],
                    mean_features[:, -context_length:],
                    mean_depth[:, -context_length:],
                    mean_presence[:, -context_length:],
                )
            )
            step_intervention = None
            if intervention_target is not None:
                target_index = step - intervention_start
                if 0 <= target_index < intervention_target.shape[1]:
                    step_intervention = {
                        "step": 0,
                        "residual_scale": intervention_scale,
                        "posterior_target": intervention_target[
                            :, target_index : target_index + 1
                        ],
                    }
            one_step_q = self.position_dyn_module.sample(
                q[:, -context_length:],
                steps=1,
                pair_attributes=pair_attributes,
                environment_tokens=environment_tokens,
                deterministic=deterministic,
                intervention=step_intervention,
            )
            q = torch.cat([q, one_step_q[:, -1:]], dim=1)
            next_attributes = (
                self.attribute_dyn_module.sample_next_with_positions(
                    q,
                    scale,
                    obj_on,
                    depth,
                    features,
                    background,
                    deterministic=deterministic,
                )
            )
            scale = torch.cat(
                [scale, next_attributes["scale"]], dim=1
            )
            obj_on = torch.cat(
                [obj_on, next_attributes["obj_on"]], dim=1
            )
            depth = torch.cat(
                [depth, next_attributes["depth"]], dim=1
            )
            features = torch.cat(
                [features, next_attributes["features"]], dim=1
            )
            background = torch.cat(
                [background, next_attributes["background"]], dim=1
            )
            mean_scale = torch.cat(
                [mean_scale, next_attributes["mu_scale"]], dim=1
            )
            mean_presence = torch.cat(
                [mean_presence, next_attributes["presence_mean"]], dim=1
            )
            mean_depth = torch.cat(
                [mean_depth, next_attributes["mu_depth"]], dim=1
            )
            mean_features = torch.cat(
                [mean_features, next_attributes["mu_features"]], dim=1
            )
        return q, scale, obj_on, depth, features, background

    def _scale_norm_from_logits(self, scale_logits):
        return self.fg_module._scale_logits_to_norm(scale_logits)

    def _fixed_scale_logits(self, batch_size, device, dtype):
        return self.fg_module.fixed_scale_logit.to(device=device, dtype=dtype).view(1, 1, 1).expand(
            batch_size, self.n_kp_enc, 2
        )

    def _reshape_proposal_maps_for_scale(self, maps, batch_size, timestep_horizon, num_static_frames):
        if maps is None:
            return None
        if maps.ndim == 5:
            if maps.shape[0] == batch_size:
                return maps[:, :num_static_frames]
            raise ValueError(
                f"Expected proposal maps [B,T,N,H,W] with B={batch_size}, got {tuple(maps.shape)}"
            )
        if maps.ndim != 4:
            raise ValueError(
                "Expected proposal maps with shape [B*T,N,H,W] or [B,T,N,H,W], "
                f"got {tuple(maps.shape)}"
            )
        total = maps.shape[0]
        if total == batch_size * timestep_horizon:
            return maps.view(batch_size, timestep_horizon, *maps.shape[1:])[:, :num_static_frames]
        if total == batch_size * num_static_frames:
            return maps.view(batch_size, num_static_frames, *maps.shape[1:])
        if total == batch_size:
            return maps.view(batch_size, 1, *maps.shape[1:])
        raise ValueError(
            "Could not infer proposal-map time dimension for scale moments: "
            f"maps.shape={tuple(maps.shape)}, batch_size={batch_size}, "
            f"timestep_horizon={timestep_horizon}, num_static_frames={num_static_frames}"
        )

    def _select_proposal_maps_for_scale(self, maps, proposal_aux):
        batch_size, num_static, num_candidates, height, width = maps.shape
        weights = proposal_aux.get("selection_weights", None) if proposal_aux is not None else None
        if weights is not None:
            if weights.ndim != 3 or weights.shape[0] != batch_size:
                raise ValueError(
                    f"Expected selection_weights [B,K,N], got {tuple(weights.shape)}"
                )
            if weights.shape[-1] != num_candidates:
                raise ValueError(
                    "selection_weights candidate dimension does not match proposal maps: "
                    f"{weights.shape[-1]} vs {num_candidates}"
                )
            return torch.einsum("bkn,btnhw->btkhw", weights.to(maps.dtype), maps)

        indices = proposal_aux.get("selected_indices", None) if proposal_aux is not None else None
        if indices is not None:
            if indices.ndim != 2 or indices.shape[0] != batch_size:
                raise ValueError(f"Expected selected_indices [B,K], got {tuple(indices.shape)}")
            gather_idx = indices.to(device=maps.device, dtype=torch.long)
            gather_idx = gather_idx.view(batch_size, 1, -1, 1, 1).expand(
                -1, num_static, -1, height, width
            )
            return maps.gather(dim=2, index=gather_idx)

        if num_candidates < self.n_kp_enc:
            raise ValueError(
                "proposal_moment scale requires at least n_kp_enc proposal maps; "
                f"got {num_candidates} candidates for n_kp_enc={self.n_kp_enc}"
            )
        return maps[:, :, :self.n_kp_enc]

    def _reshape_proposal_scale_logits_for_scale(self, scale_logits, batch_size, timestep_horizon, num_static_frames,
                                                 field_name):
        if scale_logits is None:
            return None
        if scale_logits.ndim == 4:
            if scale_logits.shape[0] == batch_size:
                return scale_logits[:, :num_static_frames]
            raise ValueError(
                f"Expected {field_name} [B,T,N,2] with B={batch_size}, "
                f"got {tuple(scale_logits.shape)}"
            )
        if scale_logits.ndim != 3:
            raise ValueError(
                f"Expected {field_name} with shape [B*T,N,2] or [B,T,N,2], "
                f"got {tuple(scale_logits.shape)}"
            )
        total = scale_logits.shape[0]
        if total == batch_size * timestep_horizon:
            return scale_logits.view(batch_size, timestep_horizon, *scale_logits.shape[1:])[:, :num_static_frames]
        if total == batch_size * num_static_frames:
            return scale_logits.view(batch_size, num_static_frames, *scale_logits.shape[1:])
        if total == batch_size:
            return scale_logits.view(batch_size, 1, *scale_logits.shape[1:])
        raise ValueError(
            f"Could not infer proposal-scale time dimension for {field_name}: "
            f"shape={tuple(scale_logits.shape)}, batch_size={batch_size}, "
            f"timestep_horizon={timestep_horizon}, num_static_frames={num_static_frames}"
        )

    def _select_proposal_scale_logits_for_scale(self, scale_logits, proposal_aux, field_name):
        batch_size, num_static, num_candidates, dims = scale_logits.shape
        if dims != 2:
            raise ValueError(f"Expected {field_name} last dim 2, got {dims}")
        weights = proposal_aux.get("selection_weights", None) if proposal_aux is not None else None
        if weights is not None:
            if weights.ndim != 3 or weights.shape[0] != batch_size:
                raise ValueError(
                    f"Expected selection_weights [B,K,N], got {tuple(weights.shape)}"
                )
            if weights.shape[-1] != num_candidates:
                raise ValueError(
                    "selection_weights candidate dimension does not match "
                    f"{field_name}: {weights.shape[-1]} vs {num_candidates}"
                )
            return torch.einsum("bkn,btnd->btkd", weights.to(scale_logits.dtype), scale_logits)

        indices = proposal_aux.get("selected_indices", None) if proposal_aux is not None else None
        if indices is not None:
            if indices.ndim != 2 or indices.shape[0] != batch_size:
                raise ValueError(f"Expected selected_indices [B,K], got {tuple(indices.shape)}")
            gather_idx = indices.to(device=scale_logits.device, dtype=torch.long)
            gather_idx = gather_idx.view(batch_size, 1, -1, 1).expand(
                -1, num_static, -1, dims
            )
            return scale_logits.gather(dim=2, index=gather_idx)

        if num_candidates < self.n_kp_enc:
            raise ValueError(
                f"{self.scale_mode} requires at least n_kp_enc proposal scale logits; "
                f"got {num_candidates} candidates for n_kp_enc={self.n_kp_enc}"
            )
        return scale_logits[:, :, :self.n_kp_enc]

    def _proposal_head_static_scale(self, proposal_aux, batch_size, timestep_horizon, num_static_frames,
                                    field_name):
        if proposal_aux is None or proposal_aux.get(field_name, None) is None:
            raise ValueError(
                f"scale_mode='{self.scale_mode}' requires proposal_aux['{field_name}']; "
                "use proposal_type='full_image_heatmap' with the proposal scale head enabled."
            )
        scale_logits = self._reshape_proposal_scale_logits_for_scale(
            proposal_aux[field_name],
            batch_size,
            timestep_horizon,
            num_static_frames,
            field_name,
        )
        scale_logits = self._select_proposal_scale_logits_for_scale(
            scale_logits, proposal_aux, field_name
        )
        scale_logits = scale_logits.mean(dim=1)
        scale_norm = self._scale_norm_from_logits(scale_logits)
        scale_norm = scale_norm.clamp(self.scale_moment_eps, 1.0 - self.scale_moment_eps)
        return norm_scale_to_logits(scale_norm, self.scale_min, self.scale_max)

    def _proposal_moment_static_scale(self, proposal_aux, batch_size, timestep_horizon, num_static_frames):
        if not self.use_scale or self._resolve_scale_mode() != "proposal_moment":
            return None
        if proposal_aux is None or proposal_aux.get("maps", None) is None:
            raise ValueError(
                "scale_mode='proposal_moment' requires proposal_aux['maps']; "
                "use proposal_type='mask_centroid' or 'full_image_heatmap'."
            )

        maps = self._reshape_proposal_maps_for_scale(
            proposal_aux["maps"], batch_size, timestep_horizon, num_static_frames
        )
        maps = self._select_proposal_maps_for_scale(maps, proposal_aux).clamp_min(0.0)
        if self.scale_moment_detach:
            maps = maps.detach()

        _, _, _, height, width = maps.shape
        dtype = maps.dtype
        device = maps.device
        y_axis = torch.linspace(self.kp_range[0], self.kp_range[1], height, device=device, dtype=dtype)
        x_axis = torch.linspace(self.kp_range[0], self.kp_range[1], width, device=device, dtype=dtype)
        try:
            yy, xx = torch.meshgrid(y_axis, x_axis, indexing="ij")
        except TypeError:
            yy, xx = torch.meshgrid(y_axis, x_axis)
        yy = yy.view(1, 1, 1, height, width)
        xx = xx.view(1, 1, 1, height, width)

        eps = self.scale_moment_eps
        mass = maps.sum(dim=(1, 3, 4))
        denom = mass.clamp_min(eps)
        mean_y = (maps * yy).sum(dim=(1, 3, 4)) / denom
        mean_x = (maps * xx).sum(dim=(1, 3, 4)) / denom
        var_y = (maps * (yy ** 2)).sum(dim=(1, 3, 4)) / denom - mean_y ** 2
        var_x = (maps * (xx ** 2)).sum(dim=(1, 3, 4)) / denom - mean_x ** 2
        radial_second_moment = (var_y + var_x).clamp_min(0.0)
        scale_norm = self.scale_moment_factor * torch.sqrt(radial_second_moment + eps)

        if self.scale_min is not None:
            scale_norm = scale_norm.clamp(self.scale_min, self.scale_max)
        else:
            scale_norm = scale_norm.clamp(eps, 1.0 - eps)

        fixed_logits = self._fixed_scale_logits(batch_size, device, dtype)
        fixed_norm = self._scale_norm_from_logits(fixed_logits)[..., 0]
        valid = mass > eps
        scale_norm = torch.where(valid, scale_norm, fixed_norm)
        scale_norm = scale_norm.unsqueeze(-1).expand(-1, -1, 2)
        return norm_scale_to_logits(scale_norm, self.scale_min, self.scale_max)

    def _proposal_static_scale(self, proposal_aux, batch_size, timestep_horizon, num_static_frames):
        if not self.use_scale:
            return None
        mode = self._resolve_scale_mode()
        if mode == "proposal_moment":
            return self._proposal_moment_static_scale(
                proposal_aux, batch_size, timestep_horizon, num_static_frames
            )
        if mode == "proposal_global_head":
            return self._proposal_head_static_scale(
                proposal_aux, batch_size, timestep_horizon, num_static_frames,
                "scale_logits_global",
            )
        if mode in {
            "proposal_local_head",
            "proposal_local_head_framewise",
        }:
            return self._proposal_head_static_scale(
                proposal_aux, batch_size, timestep_horizon, num_static_frames,
                "scale_logits_local",
            )
        return None

    def _apply_static_scale_posterior(self, mu_scale, logvar_scale, z_scale, scale_static, batch_size, timestep_horizon,
                                      deterministic):
        if scale_static is None:
            return mu_scale, logvar_scale, z_scale
        mu_scale = scale_static.view(batch_size, 1, self.n_kp_enc, 2).expand(
            -1, timestep_horizon, -1, -1
        ).reshape_as(mu_scale)
        if deterministic:
            z_scale = mu_scale
        else:
            z_scale = reparameterize(mu_scale, logvar_scale)
        return mu_scale, logvar_scale, z_scale

    def _proposal_selection_enabled(self):
        if is_legacy_proposal_selection(self.proposal_selection_method):
            return False
        if self.proposal_selection_method in ("direct", "identity"):
            return False
        if self.proposal_type == "patch":
            return True
        return (
            self.n_proposal_candidates > self.n_kp_enc
        )

    def _proposal_slot_feature_dim(self):
        dim = 0
        if self.proposal_slot_attention_use_position:
            dim += 2
        if self.proposal_slot_attention_use_score:
            dim += 1
        if self.proposal_slot_attention_use_variance:
            dim += self.proposal_var_feature_dim
        if dim <= 0:
            raise ValueError(
                "slot-attention proposal selection needs at least one proposal feature. "
                "Enable one of proposal_slot_attention_use_position, "
                "proposal_slot_attention_use_score, or proposal_slot_attention_use_variance."
            )
        return dim

    def _build_proposal_slot_features(self, kp_dense, var_dense):
        features = []
        if self.proposal_slot_attention_use_position:
            features.append(kp_dense)
        if self.proposal_slot_attention_use_score:
            scores = standardize_scores(proposal_scores_from_variance(var_dense))
            features.append(scores.unsqueeze(-1))
        if self.proposal_slot_attention_use_variance:
            var_features = var_dense
            if var_features.shape[-1] < self.proposal_var_feature_dim:
                pad = self.proposal_var_feature_dim - var_features.shape[-1]
                var_features = F.pad(var_features, (0, pad))
            elif var_features.shape[-1] > self.proposal_var_feature_dim:
                var_features = var_features[..., :self.proposal_var_feature_dim]
            var_features = var_features - var_features.mean(dim=1, keepdim=True)
            var_features = var_features / var_features.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
            features.append(var_features)
        return torch.cat(features, dim=-1)

    def _select_dense_proposals(self, kp_dense, var_dense, queries=None, k=None, method=None):
        method = (
            self.proposal_selection_method
            if method is None
            else normalize_proposal_selection_method(method)
        )
        k = self.n_kp_enc if k is None else min(int(k), kp_dense.shape[1])
        if method in ("direct", "identity"):
            indices = torch.arange(k, device=kp_dense.device, dtype=torch.long).view(1, -1)
            indices = indices.expand(kp_dense.shape[0], -1)
            return kp_dense[:, :k], indices, None
        if method in ("variance", "topk_variance", "variance_topk"):
            selected, indices = select_topk_variance(kp_dense, var_dense, k)
            return selected, indices, None
        if method in ("variance_nms", "nms", "proposal_nms"):
            selected, indices = select_variance_nms(
                kp_dense, var_dense, k, image_size=self.image_size,
                box_size_px=self.proposal_nms_box_size_px, iou_thresh=self.proposal_nms_iou_thresh
            )
            return selected, indices, None
        if method in ENTMAX_METHODS:
            selected, indices, weights = select_soft_nms_entmax(
                kp_dense, var_dense, k, image_size=self.image_size,
                tau=self.proposal_entmax_tau, alpha=self.proposal_entmax_alpha,
                gamma=self.proposal_soft_nms_gamma,
                sigma_px=self.proposal_soft_nms_sigma_px,
            )
            return selected, indices, weights
        if method in SLOT_ATTENTION_METHODS:
            if k != self.n_kp_enc:
                raise ValueError(
                    "slot-attention proposal selection is only supported for "
                    f"n_kp_enc={self.n_kp_enc} slots, got k={k}."
                )
            if self.proposal_slot_attention is None:
                raise RuntimeError("proposal_slot_attention module was not initialized")
            features = self._build_proposal_slot_features(kp_dense, var_dense)
            selected, indices, weights = self.proposal_slot_attention(kp_dense, features)
            return selected, indices, weights
        if method in ("soft_assignment", "soft", "sinkhorn_soft_assignment"):
            scores = proposal_scores_from_variance(var_dense)
            if queries is None:
                queries, _ = select_variance_nms(
                    kp_dense, var_dense, k, image_size=self.image_size,
                    box_size_px=self.proposal_nms_box_size_px, iou_thresh=self.proposal_nms_iou_thresh
                )
            assigned, weights = soft_assign_proposals(
                kp_dense, scores, queries, tau=self.proposal_soft_tau,
                sinkhorn_iters=self.proposal_soft_sinkhorn_iters
            )
            indices = weights.argmax(dim=-1)
            return assigned, indices, weights
        raise ValueError(f"unknown proposal_selection_method: {self.proposal_selection_method}")

    def _select_dense_proposals_for_frames(self, x_frames, x_prior_frames, queries=None, k=None, method=None):
        kp_dense, var_dense, proposal_aux = self.fg_module.encode_dense_prior(x_prior_frames, return_aux=True)
        selected, indices, weights = self._select_dense_proposals(
            kp_dense, var_dense, queries=queries, k=k, method=method
        )
        proposal_aux = {**proposal_aux, "selected_indices": indices}
        if weights is not None:
            proposal_aux = {**proposal_aux, "selection_weights": weights}
        return selected, indices, weights, kp_dense, var_dense, proposal_aux

    @staticmethod
    def _normalize_proposal_context_indices(proposal_context_indices, sequence_length):
        if proposal_context_indices is None:
            return None
        if torch.is_tensor(proposal_context_indices):
            raw_indices = proposal_context_indices.detach().cpu().tolist()
        else:
            raw_indices = list(proposal_context_indices)

        indices = []
        seen = set()
        for index in raw_indices:
            index = int(index)
            if index < 0 or index >= int(sequence_length) or index in seen:
                continue
            indices.append(index)
            seen.add(index)
        if not indices:
            return None
        return indices

    @staticmethod
    def _flatten_context_proposal_aux(proposal_aux, batch_size, num_context_frames):
        if proposal_aux is None:
            return None
        flat_aux = {}
        total = int(batch_size) * int(num_context_frames)
        for key, value in proposal_aux.items():
            if torch.is_tensor(value) and value.shape[0] == total:
                if value.ndim == 1:
                    flat_aux[key] = value.reshape(batch_size, num_context_frames)
                else:
                    value = value.reshape(batch_size, num_context_frames, *value.shape[1:])
                    flat_aux[key] = value.reshape(
                        batch_size,
                        num_context_frames * value.shape[2],
                        *value.shape[3:]
                    )
            else:
                flat_aux[key] = value
        return flat_aux

    def _select_context_dense_proposals_for_frames(
        self,
        x,
        x_prior,
        context_indices,
        aggregate="pool_nms",
        scale_source="selected_context",
    ):
        aggregate = str(aggregate).strip().lower()
        if aggregate != "pool_nms":
            raise ValueError(
                "Only proposal_context_aggregate='pool_nms' is currently supported"
            )
        scale_source = str(scale_source).strip().lower()
        if scale_source not in {"selected_context", "context", "selected"}:
            raise ValueError(
                "Only proposal_context_scale_source='selected_context' is currently supported"
            )
        if self.proposal_type == "patch":
            raise ValueError(
                "proposal_context_mode currently requires a full-image proposal module"
            )
        if (
            is_legacy_proposal_selection(self.proposal_selection_method)
            or self.proposal_selection_method in ("direct", "identity")
        ):
            raise ValueError(
                "proposal_context_mode requires a non-legacy proposal selector "
                "such as proposal_selection_method='variance_nms'"
            )

        batch_size = x.shape[0]
        context_index_tensor = torch.as_tensor(
            context_indices, device=x.device, dtype=torch.long
        )
        x_context = x.index_select(1, context_index_tensor).reshape(-1, *x.shape[2:])
        x_prior_context = x_prior.index_select(1, context_index_tensor).reshape(
            -1, *x_prior.shape[2:]
        )
        kp_context, var_context, proposal_aux = self.fg_module.encode_dense_prior(
            x_prior_context, return_aux=True
        )

        num_context_frames = len(context_indices)
        num_candidates = kp_context.shape[1]
        kp_pool = kp_context.reshape(
            batch_size, num_context_frames * num_candidates, *kp_context.shape[2:]
        )
        var_pool = var_context.reshape(
            batch_size, num_context_frames * num_candidates, *var_context.shape[2:]
        )
        selected, indices, weights = self._select_dense_proposals(
            kp_pool,
            var_pool,
            k=self.n_kp_enc,
            method=self.proposal_selection_method,
        )

        proposal_aux = self._flatten_context_proposal_aux(
            proposal_aux, batch_size, num_context_frames
        )
        proposal_aux = {
            **proposal_aux,
            "kp": kp_pool,
            "var": var_pool,
            "selected_indices": indices,
            "proposal_context_active": True,
            "proposal_context_kp": kp_pool,
            "proposal_context_indices": context_index_tensor,
            "proposal_context_selected_context_slots": torch.div(
                indices, num_candidates, rounding_mode="floor"
            ),
            "proposal_context_selected_candidates": indices.remainder(num_candidates),
        }
        proposal_aux["proposal_context_selected_frames"] = context_index_tensor[
            proposal_aux["proposal_context_selected_context_slots"]
        ]
        if weights is not None:
            proposal_aux = {**proposal_aux, "selection_weights": weights}
        return selected, indices, weights, proposal_aux

    @staticmethod
    def _gather_dense_values(values, indices):
        batch_indices = torch.arange(values.shape[0], device=values.device).view(-1, 1)
        return values[batch_indices, indices]

    def reset_prior(self):
        if self.fg_module.proposal_module is None:
            self.fg_module.prior.reset_parameters()
        else:
            self.fg_module.proposal_module.reset_parameters()

    def info(self):
        log_str = f'prior (patch) kp filtering: {self.n_kp_total} -> prior kp: {self.n_kp_prior}\n'
        log_str += f'prior (patch) kp filtering method: {self.filtering_heuristic}\n'
        log_str += f'prior patch size: {self.patch_size}\n'
        log_str += f'# posterior particles: {self.n_kp_enc}\n'
        log_str += f'particle visual feature dim: {self.learned_feature_dim}\n'
        log_str += f'bg visual feature dim: {self.bg_learned_feature_dim}\n'
        log_str += f'posterior object patch size: {self.obj_patch_size}\n'
        log_str += f'minimal latent flags: scale={self.use_scale}, depth={self.use_depth}, transparency={self.use_transparency}, recenter={self.use_recentering}, recenter_update_position={self.recenter_update_position}, recenter_weight_mode={self.recenter_weight_mode}, scale_mode={self.scale_mode}, scale_decode_mode={self.scale_decode_mode}, scale_bounds=({self.scale_min}, {self.scale_max})\n'
        if self.scale_mode == "proposal_moment":
            log_str += (
                f'proposal moment scale: factor={self.scale_moment_factor}, '
                f'eps={self.scale_moment_eps}, detach={self.scale_moment_detach}\n'
            )
        if self.scale_mode in {
            "proposal_global_head",
            "proposal_local_head",
            "proposal_local_head_framewise",
        }:
            log_str += (
                f'proposal scale head: mode={self.scale_mode}, '
                f'init={self.proposal_scale_head_init}, '
                f'init_logit={self.proposal_scale_init_logit:.4f}\n'
            )
        log_str += f'proposal type: {self.proposal_type}\n'
        log_str += f'proposal selection method: {self.proposal_selection_method}\n'
        log_str += f'prior proposal selection method: {self.prior_proposal_selection_method}\n'
        log_str += f'proposal candidates: {self.n_proposal_candidates}\n'
        log_str += f'proposal entmax alpha: {self.proposal_entmax_alpha}\n'
        log_str += f'proposal entmax tau: {self.proposal_entmax_tau}\n'
        log_str += f'proposal soft nms gamma: {self.proposal_soft_nms_gamma}\n'
        log_str += f'proposal soft nms sigma px: {self.proposal_soft_nms_sigma_px}\n'
        log_str += f'proposal slot attention iters: {self.proposal_slot_attention_iters}\n'
        log_str += f'proposal slot attention dim: {self.proposal_slot_attention_dim}\n'
        log_str += f'proposal slot attention tau: {self.proposal_slot_attention_tau}\n'
        if self.proposal_type != "patch":
            log_str += f'proposal backbone: {self.proposal_backbone}\n'
        if self.use_fixed_background:
            if self.learn_fixed_RGB_background:
                bg_mode = "learned_rgb_vector"
            elif self.learn_fixed_background:
                bg_mode = "learned_full_frame_tensor"
            else:
                bg_mode = "fixed_full_frame_tensor"
        else:
            bg_mode = "encoded_background"
        log_str += f'background mode: {bg_mode}\n'
        # cnns output sizes
        # prior
        prior_cnn_size = self.fg_module.prior.enc.conv_output_size
        # posterior - objects
        fg_cnn_size = self.fg_module.particle_attribute_enc.cnn.conv_output_size
        # posterior - bg
        bg_cnn_size = self.bg_module.bg_cnn_enc.conv_output_size
        log_str += f'cnn pre-pool out sizes: prior-{prior_cnn_size}, obj enc-{fg_cnn_size}, bg enc-{bg_cnn_size}\n'
        # object decoder
        dec_upsample_l = int(np.log(self.fg_module.object_dec.patch_size[0]) // np.log(2)) - 3
        log_str += f'object decoder # upsampling layers: {dec_upsample_l}\n'
        # tracking
        log_str += f'correlation maps for tracking: {self.fg_module.use_correlation_heatmaps}\n'
        # dynamic module
        log_str += f'dynamics prior type: {self.dynamics_prior_type}\n'
        log_str += (
            'attribute dynamics history length: '
            f'{self.attribute_dynamics_history_length}\n'
        )
        log_str += f'attribute prior type: {self.attribute_prior_type}\n'
        if self.uses_factorized_position_prior:
            if hasattr(self.position_dyn_module, "temporal_relative_bias"):
                log_str += (
                    "dynamics temporal relative bias: "
                    f"{self.position_dyn_module.temporal_relative_bias}\n"
                )
            if hasattr(self.position_dyn_module, "particle_index_bias"):
                log_str += (
                    "dynamics particle-index bias: "
                    f"{self.position_dyn_module.particle_index_bias}\n"
                )
            if hasattr(
                self.position_dyn_module, "acceleration_bound_enabled"
            ):
                log_str += (
                    "dynamics acceleration bound: "
                    f"{self.position_dyn_module.acceleration_bound_enabled}"
                    f" (max_px={self.position_dyn_module.max_acceleration_px})\n"
                )
            if hasattr(self.position_dyn_module, "velocity_smoother"):
                smoother = self.position_dyn_module.velocity_smoother
                smoother_name = smoother.__class__.__name__
                smoother_mode = getattr(smoother, "mode", "identity")
                smoother_d_model = getattr(smoother, "d_model", None)
                smoother_d_state = getattr(smoother, "d_state", None)
                smoother_n_layers = getattr(smoother, "n_layers", None)
                log_str += (
                    "velocity smoother: "
                    f"{smoother_name}, mode={smoother_mode}, "
                    f"d_model={smoother_d_model}, "
                    f"d_state={smoother_d_state}, "
                    f"n_layers={smoother_n_layers}\n"
                )
            if hasattr(self.position_dyn_module, "collision_transition_mode"):
                log_str += (
                    "collision transition mode: "
                    f"{self.position_dyn_module.collision_transition_mode}\n"
                )
                log_str += (
                    "collision input features: "
                    "velocity="
                    f"{self.position_dyn_module.collision_use_velocity_features}, "
                    "scale="
                    f"{self.position_dyn_module.collision_use_scale_features}, "
                    "content="
                    f"{self.position_dyn_module.collision_use_content_features}\n"
                )
                transition = getattr(
                    self.position_dyn_module,
                    "bounded_residual_transition",
                    None,
                )
                if transition is not None:
                    log_str += (
                        "bounded residual eta: "
                        f"use_eta={transition.use_eta}, "
                        f"mode={transition.eta_mode}, "
                        f"range=({transition.eta_min_px}, "
                        f"{transition.eta_max_px}), "
                        f"init={transition.eta_init_px}\n"
                    )
            dynamics_size_dict = calc_model_size(self.position_dyn_module)
            dynamics_label = self.dynamics_prior_type
        else:
            log_str += (
                "pint relative positional bias: "
                f"{self.dyn_module.particle_transformer.positional_bias}\n"
            )
            dynamics_size_dict = calc_model_size(self.dyn_module)
            dynamics_label = "pint"
        dynamics_n_params = dynamics_size_dict['n_params']
        log_str += (
            f'{dynamics_label} trainable parameters: {dynamics_n_params} '
            f'({dynamics_n_params / (10 ** 6):.4f}M)\n'
        )
        # num parameters and model size
        size_dict = calc_model_size(self)
        size_mb = size_dict['size_mb']
        n_params = size_dict['n_params']
        log_str += f'trainable parameters: {n_params} ({n_params / (10 ** 6):.4f}M)\n'
        log_str += f'estimated size on disk: {size_mb:.3f}MB\n'
        return log_str

    def get_bg_mask_from_particle_glimpses(self, z, z_obj_on, mask_size):
        """
        generates a mask based on particles position and the scale. Masks are squares.
        """
        obj_fmap_masks = create_masks_fast(z.detach(), anchor_s=self.anchor_s, feature_dim=mask_size)
        obj_fmap_masks = obj_fmap_masks.clamp(0, 1) * z_obj_on[:, :, None, None, None].detach()
        bg_mask = 1 - obj_fmap_masks.squeeze(2).sum(1, keepdim=True).clamp(0, 1)
        return bg_mask

    def encode_all(self, x, deterministic=False, x_prior=None, warmup=False, noisy=False, reshape=True,
                   train_prior=False, num_static_frames=4):
        """
        sequential encoding per-timestep, for tracking purposes
        reshape: whether to reshape to [bs * timestep_horizon, ...]
        train_prior: should the prior (proposal) keypoints have gradients
        num_static_frames: the number of frames that are optimized w.r.t the constant prior and not the dynamics
        """
        # a wrapper function to convert RGB image to latent particles
        # x: [bs, T + 1, ...]
        batch_size, timestep_horizon = x.size(0), x.size(1)
        num_static_frames = min(num_static_frames, timestep_horizon)
        if x_prior is None:
            x_prior = x
        # for the first time step, standard encoding
        filtering_heuristic = 'random' if (warmup or noisy) else self.filtering_heuristic
        kp_p = self.fg_module.encode_prior(x[:, :num_static_frames].reshape(-1, *x.shape[2:]),
                                           x_prior=x_prior[:, :num_static_frames].reshape(-1, *x_prior.shape[2:]),
                                           filtering_heuristic=filtering_heuristic)
        kp_p = kp_p.reshape(batch_size, num_static_frames, *kp_p.shape[1:])  # [bs, n_stat_frames, n_kp_p, 2]

        kp_p = kp_p if train_prior else kp_p.detach()
        kp_init = kp_p[:, 0]  # first timestep
        if self.filtering_heuristic == 'none':
            # n_kp_prior -> n_kp_enc
            kp_init = self.fg_module.particle_mixer(x[:, 0], kp_init)
        fg_dict = self.fg_module.encode_all(x[:, 0], deterministic=deterministic, warmup=warmup, noisy=noisy,
                                            kp_init=kp_init, refinement_iter=True)
        kp_p = kp_p.detach()  # freeze w.r.t to kl-divergence
        mu = fg_dict['mu']
        logvar = fg_dict['logvar']
        z_base = fg_dict['z_base']
        z = fg_dict['z']
        mu_offset = fg_dict['mu_offset']
        logvar_offset = fg_dict['logvar_offset']
        mu_features = fg_dict['mu_features']
        logvar_features = fg_dict['logvar_features']
        z_features = fg_dict['z_features']
        cropped_objects = fg_dict['cropped_objects']
        obj_on_a = fg_dict['obj_on_a']
        obj_on_b = fg_dict['obj_on_b']
        z_obj_on = fg_dict['obj_on']
        mu_depth = fg_dict['mu_depth']
        logvar_depth = fg_dict['logvar_depth']
        z_depth = fg_dict['z_depth']
        mu_scale = fg_dict['mu_scale']
        logvar_scale = fg_dict['logvar_scale']
        z_scale = fg_dict['z_scale']

        # initialize lists to collect all outputs
        mus, logvars, zs, z_bases = [mu], [logvar], [z], [z_base]
        mu_offsets, logvar_offsets = [mu_offset], [logvar_offset]
        mu_featuress, logvar_featuress, z_featuress = [mu_features], [logvar_features], [z_features]
        cropped_objectss = [cropped_objects]
        obj_on_as, obj_on_bs, z_obj_ons = [obj_on_a], [obj_on_b], [z_obj_on]
        mu_depths, logvar_depths, z_depths = [mu_depth], [logvar_depth], [z_depth]
        mu_scales, logvar_scales, z_scales = [mu_scale], [logvar_scale], [z_scale]

        for i in range(1, timestep_horizon):
            # tracking, search for mu_tot in the area of the previous mu
            mu_prev = zs[-1].detach()
            cropped_objects_prev = cropped_objectss[-1].detach()
            cropped_objects_prev = cropped_objects_prev.view(-1, *cropped_objects_prev.shape[2:])
            mu_scale_prev = z_scales[-1].detach()
            fg_dict = self.fg_module.encode_all(x[:, i], deterministic=deterministic, warmup=warmup,
                                                noisy=noisy, kp_init=mu_prev,
                                                cropped_objects_prev=cropped_objects_prev, scale_prev=mu_scale_prev)
            mu = fg_dict['mu']
            logvar = fg_dict['logvar']
            z_base = fg_dict['z_base']
            z = fg_dict['z']
            mu_offset = fg_dict['mu_offset']
            logvar_offset = fg_dict['logvar_offset']
            mu_features = fg_dict['mu_features']
            logvar_features = fg_dict['logvar_features']
            z_features = fg_dict['z_features']
            cropped_objects = fg_dict['cropped_objects']
            obj_on_a = fg_dict['obj_on_a']
            obj_on_b = fg_dict['obj_on_b']
            z_obj_on = fg_dict['obj_on']
            mu_depth = fg_dict['mu_depth']
            logvar_depth = fg_dict['logvar_depth']
            z_depth = fg_dict['z_depth']
            mu_scale = fg_dict['mu_scale']
            logvar_scale = fg_dict['logvar_scale']
            z_scale = fg_dict['z_scale']

            mus.append(mu)
            logvars.append(logvar)
            z_bases.append(z_base)
            zs.append(z)
            mu_offsets.append(mu_offset)
            logvar_offsets.append(logvar_offset)
            mu_featuress.append(mu_features)
            logvar_featuress.append(logvar_features)
            z_featuress.append(z_features)
            cropped_objectss.append(cropped_objects)
            obj_on_as.append(obj_on_a)
            obj_on_bs.append(obj_on_b)
            z_obj_ons.append(z_obj_on)
            mu_depths.append(mu_depth)
            logvar_depths.append(logvar_depth)
            z_depths.append(z_depth)
            mu_scales.append(mu_scale)
            logvar_scales.append(logvar_scale)
            z_scales.append(z_scale)

        # pad the kp proposals (prior) tensor, only care about t=[0, num_static_frames]
        num_pad = len(mus) - kp_p.shape[1]
        if num_pad > 0:
            kp_p_pad = kp_p[:, -1:].detach()
            kp_p = torch.cat([kp_p, kp_p_pad.repeat(1, num_pad, 1, 1)], dim=1)
        kp_ps = kp_p
        mus = torch.stack(mus, dim=1)
        logvars = torch.stack(logvars, dim=1)
        z_bases = torch.stack(z_bases, dim=1)
        zs = torch.stack(zs, dim=1)
        mu_offsets = torch.stack(mu_offsets, dim=1)
        logvar_offsets = torch.stack(logvar_offsets, dim=1)
        mu_featuress = torch.stack(mu_featuress, dim=1)
        logvar_featuress = torch.stack(logvar_featuress, dim=1)
        z_featuress = torch.stack(z_featuress, dim=1)
        cropped_objectss = torch.stack(cropped_objectss, dim=1)
        obj_on_as = torch.stack(obj_on_as, dim=1)
        obj_on_bs = torch.stack(obj_on_bs, dim=1)
        z_obj_ons = torch.stack(z_obj_ons, dim=1)
        mu_depths = torch.stack(mu_depths, dim=1)
        logvar_depths = torch.stack(logvar_depths, dim=1)
        z_depths = torch.stack(z_depths, dim=1)
        mu_scales = torch.stack(mu_scales, dim=1)
        logvar_scales = torch.stack(logvar_scales, dim=1)
        z_scales = torch.stack(z_scales, dim=1)

        if reshape:
            # reshape to [bs * timestep_horizon, ...]
            kp_ps = kp_ps.view(-1, *kp_ps.shape[2:])
            mus = mus.view(-1, *mus.shape[2:])
            logvars = logvars.view(-1, *logvars.shape[2:])
            z_bases = z_bases.view(-1, *z_bases.shape[2:])
            zs = zs.view(-1, *zs.shape[2:])
            mu_offsets = mu_offsets.view(-1, *mu_offsets.shape[2:])
            logvar_offsets = logvar_offsets.view(-1, *logvar_offsets.shape[2:])
            mu_featuress = mu_featuress.view(-1, *mu_featuress.shape[2:])
            logvar_featuress = logvar_featuress.view(-1, *logvar_featuress.shape[2:])
            z_featuress = z_featuress.view(-1, *z_featuress.shape[2:])
            cropped_objectss = cropped_objectss.view(-1, *cropped_objectss.shape[2:])
            obj_on_as = obj_on_as.view(-1, *obj_on_as.shape[2:])
            obj_on_bs = obj_on_bs.view(-1, *obj_on_bs.shape[2:])
            z_obj_ons = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
            mu_depths = mu_depths.view(-1, *mu_depths.shape[2:])
            logvar_depths = logvar_depths.view(-1, *logvar_depths.shape[2:])
            z_depths = z_depths.view(-1, *z_depths.shape[2:])
            mu_scales = mu_scales.view(-1, *mu_scales.shape[2:])
            logvar_scales = logvar_scales.view(-1, *logvar_scales.shape[2:])
            z_scales = z_scales.view(-1, *z_scales.shape[2:])

        output_dict = {'kp_p': kp_ps, 'mu': mus, 'logvar': logvars, 'z_base': z_bases, 'z': zs, 'mu_offset': mu_offsets,
                       'logvar_offset': logvar_offsets, 'mu_features': mu_featuress,
                       'logvar_features': logvar_featuress, 'z_features': z_featuress,
                       'cropped_objects_original': cropped_objectss, 'obj_on_a': obj_on_as, 'obj_on_b': obj_on_bs,
                       'obj_on': z_obj_ons,
                       'mu_depth': mu_depths, 'logvar_depth': logvar_depths, 'z_depth': z_depths, 'mu_scale': mu_scales,
                       'logvar_scale': logvar_scales, 'z_scale': z_scales}
        return output_dict

    def decode_all(self, z, z_features, z_bg, obj_on, z_depth=None, noisy=False, z_scale=None):
        # a wrapper function to convert latent particles to an RGB image
        # Disabled rendering attributes are structural constants. Enforce
        # this at the decoder boundary as a final rollout guard.
        if not self.use_transparency:
            obj_on = torch.ones_like(obj_on)
        if not self.use_depth:
            z_depth = (
                torch.zeros_like(z_depth)
                if z_depth is not None
                else z.new_zeros(*z.shape[:-1], 1)
            )
        # foreground
        recenter_bg = self._recenter_background_reference(z.shape[0], z.device, z.dtype)
        fg_dict = self.fg_module.decode_all(
            z, z_features, obj_on, z_depth=z_depth, noisy=noisy, z_scale=z_scale,
            recenter_bg=recenter_bg
        )
        dec_objects = fg_dict['dec_objects']
        dec_objects_trans = fg_dict['dec_objects_trans']
        alpha_masks = fg_dict['alpha_masks']
        if self.use_fg_derived_bg_mask:
            bg_mask = fg_dict['bg_mask']
        else:
            bg_mask = torch.ones_like(fg_dict['bg_mask'])
        # background
        bg = self._decode_background(z_bg)
        rec = self._compose_bg_fg(bg, dec_objects_trans, bg_mask)
        decoder_out = {'rec': rec, 'dec_objects': dec_objects, 'dec_objects_trans': dec_objects_trans,
                       'bg': bg, 'alpha_masks': alpha_masks}

        return decoder_out

    def sample(
        self,
        x,
        num_steps=10,
        deterministic=True,
        bg_masks_from_fg=False,
        cond_steps=None,
        num_static_frames=None,
        return_z=False,
        detach_z=True,
        decode=True,
        proposal_context_indices=None,
        proposal_context_aggregate="pool_nms",
        proposal_context_scale_source="selected_context",
        position_intervention=None,
        sequence_indices=None,
    ):
        """
        (Conditioanl) Sampling from DDLP: x is the conditional frames, encoded to latent particles
         which are unrolled to the future with PINT, and the predicted particles are then decoded to a sequence
         of RGB images.
        """
        # x: [bs, T, ...]
        # encode-decode
        batch_size, timestep_horizon_all = x.size(0), x.size(1)
        timestep_horizon = self.timestep_horizon if cond_steps is None else cond_steps
        if num_static_frames is None:
            num_static_frames = self.num_static_frames
        num_static_frames = max(
            1, min(int(num_static_frames), timestep_horizon)
        )

        # sequential
        recenter_bg = self._recenter_background_reference(
            batch_size * timestep_horizon, x.device, x.dtype
        )
        fg_dict = self.fg_sequential_opt(x[:, :timestep_horizon], deterministic=deterministic,
                                         x_prior=x[:, :timestep_horizon], reshape=True,
                                         num_static_frames=num_static_frames,
                                         recenter_bg=recenter_bg,
                                         proposal_context_indices=proposal_context_indices,
                                         proposal_context_aggregate=proposal_context_aggregate,
                                         proposal_context_scale_source=proposal_context_scale_source,
                                         sequence_indices=sequence_indices)

        x_in = x[:, :timestep_horizon].reshape(-1, *x.shape[2:])  # [bs * T, ...]
        # encoder
        z = fg_dict['z']
        z_features = fg_dict['z_features']
        z_obj_on = fg_dict['obj_on']
        z_depth = fg_dict['z_depth']
        z_scale = fg_dict['z_scale']

        # Resolve static attributes once, then use the same tensors for
        # conditioning-frame decoding, prior conditioning, and future decode.
        z_features_context, z_features_static = self._build_decode_features(
            fg_dict["mu_features"],
            fg_dict["z_features"],
            batch_size,
            timestep_horizon,
            num_static_frames,
        )
        z_scale_decode, z_scale_static = self._build_decode_scales(
            fg_dict["mu_scale"],
            z_scale,
            batch_size,
            timestep_horizon,
            num_static_frames,
        )
        fg_dec_dict = self.fg_module.decode_all(
            z,
            z_features_context,
            z_obj_on,
            z_depth=z_depth,
            noisy=False,
            z_scale=z_scale_decode,
            recenter_bg=recenter_bg,
        )

        # decoder
        if self.use_fg_derived_bg_mask:
            bg_mask = fg_dec_dict['bg_mask']
        else:
            bg_mask = torch.ones_like(fg_dec_dict['bg_mask'])
        dec_objects_trans = fg_dec_dict['dec_objects_trans']

        if self.use_fg_derived_bg_mask:
            if bg_masks_from_fg:
                bg_enc_mask = bg_mask
            else:
                bg_enc_mask = self.get_bg_mask_from_particle_glimpses(z, z_obj_on, mask_size=x_in.shape[-1])
        else:
            bg_enc_mask = None
        bg_dict = self._encode_background(x_in, bg_enc_mask, deterministic)
        z_bg, z_bg_static = self._build_decode_background(
            bg_dict['z_bg'],
            batch_size,
            timestep_horizon,
            num_static_frames,
            apply_bg_shuffle=False,
        )
        bg = self._decode_background(z_bg)

        # stitch
        rec = self._compose_bg_fg(bg, dec_objects_trans, bg_mask)
        rec = rec.view(batch_size, -1, *rec.shape[1:])

        z_v = z.view(batch_size, timestep_horizon, *z.shape[1:])
        z_scale_v = z_scale_decode.view(
            batch_size, timestep_horizon, *z_scale_decode.shape[1:]
        )
        z_obj_on_v = z_obj_on.view(batch_size, timestep_horizon, *z_obj_on.shape[1:])
        z_depth_v = z_depth.view(batch_size, timestep_horizon, *z_depth.shape[1:])
        z_features_v = z_features.view(batch_size, timestep_horizon, *z_features.shape[1:])
        z_bg_features_v = z_bg.view(batch_size, timestep_horizon, *z_bg.shape[1:])

        # dynamics
        if self.uses_factorized_position_prior:
            mu_q_v = (
                fg_dict["z_base"] + fg_dict["mu_offset"]
            ).view(batch_size, timestep_horizon, self.n_kp_enc, 2)
            if z_features_static is None:
                z_features_static = z_features_context.view(
                    batch_size, timestep_horizon, *z_features_context.shape[1:]
                )[:, -1]
            scale_for_prior = self._resolve_static_scale_for_prior(
                z_scale_decode,
                z_scale_static,
                batch_size,
                timestep_horizon,
                num_static_frames,
            )
            scale_for_decode = (
                scale_for_prior
                if scale_for_prior is not None
                else z_scale_v[:, -1]
            )
            environment_tokens = None
            if hasattr(self.position_dyn_module, "encode_environment"):
                environment_tokens = self.position_dyn_module.encode_environment(
                    x[:, :num_static_frames],
                    bg_mask.view(
                        batch_size,
                        timestep_horizon,
                        *bg_mask.shape[1:],
                    )[:, :num_static_frames],
                )
            if getattr(
                self.position_dyn_module,
                "requires_interleaved_attribute_rollout",
                False,
            ):
                mean_scale = fg_dict["mu_scale"].view(
                    batch_size,
                    timestep_horizon,
                    *fg_dict["mu_scale"].shape[1:],
                )
                mean_features = fg_dict["mu_features"].view(
                    batch_size,
                    timestep_horizon,
                    *fg_dict["mu_features"].shape[1:],
                )
                mean_depth = fg_dict["mu_depth"].view(
                    batch_size,
                    timestep_horizon,
                    *fg_dict["mu_depth"].shape[1:],
                )
                obj_on_a_history = fg_dict["obj_on_a"].view(
                    batch_size,
                    timestep_horizon,
                    *fg_dict["obj_on_a"].shape[1:],
                )
                obj_on_b_history = fg_dict["obj_on_b"].view(
                    batch_size,
                    timestep_horizon,
                    *fg_dict["obj_on_b"].shape[1:],
                )
                mean_presence = obj_on_a_history / (
                    obj_on_a_history + obj_on_b_history
                ).clamp_min(1e-8)
                (
                    z_dyn,
                    z_scale_dyn,
                    z_obj_on_dyn,
                    z_depth_dyn,
                    z_features_dyn,
                    z_bg_features_dyn,
                ) = self._sample_interleaved_temporal_pair_rollout(
                    mu_q_v,
                    z_scale_v,
                    z_obj_on_v,
                    z_depth_v,
                    z_features_v,
                    z_bg_features_v,
                    mean_scale,
                    mean_presence,
                    mean_depth,
                    mean_features,
                    steps=num_steps,
                    deterministic=deterministic,
                    environment_tokens=environment_tokens,
                    position_intervention=position_intervention,
                )
            else:
                pair_attributes_for_prior = None
                if getattr(
                    self.position_dyn_module,
                    "requires_pair_attributes",
                    False,
                ):
                    pair_attributes_for_prior = (
                        self._build_static_foreground_pair_attributes(
                            fg_dict["mu_scale"],
                            fg_dict["mu_features"],
                            fg_dict["mu_depth"],
                            fg_dict["obj_on_a"],
                            fg_dict["obj_on_b"],
                            batch_size,
                            timestep_horizon,
                            num_static_frames,
                        )
                    )
                z_dyn = self.position_dyn_module.sample(
                    mu_q_v,
                    steps=num_steps,
                    scale=scale_for_prior,
                    content=z_features_static,
                    pair_attributes=pair_attributes_for_prior,
                    environment_tokens=environment_tokens,
                    deterministic=deterministic,
                    intervention=position_intervention,
                )

                z_features_dyn = torch.cat(
                    [
                        z_features_context.view(
                            batch_size,
                            timestep_horizon,
                            *z_features_context.shape[1:],
                        ),
                        z_features_static[:, None].expand(
                            -1, num_steps, -1, -1
                        ),
                    ],
                    dim=1,
                )
                z_scale_dyn = torch.cat(
                    [
                        z_scale_v,
                        scale_for_decode[:, None].expand(
                            -1, num_steps, -1, -1
                        ),
                    ],
                    dim=1,
                )
                z_obj_on_dyn = torch.cat(
                    [
                        z_obj_on_v,
                        z_obj_on_v[:, -1:].expand(-1, num_steps, -1),
                    ],
                    dim=1,
                )
                z_depth_dyn = torch.cat(
                    [
                        z_depth_v,
                        z_depth_v[:, -1:].expand(
                            -1, num_steps, -1, -1
                        ),
                    ],
                    dim=1,
                )
                z_bg_features_dyn = torch.cat(
                    [
                        z_bg_features_v,
                        (
                            z_bg_static
                            if z_bg_static is not None
                            else z_bg_features_v[:, -1]
                        )[:, None].expand(-1, num_steps, -1),
                    ],
                    dim=1,
                )
                if self.attribute_dyn_module is not None:
                    (
                        z_scale_dyn,
                        z_obj_on_dyn,
                        z_depth_dyn,
                        z_features_dyn,
                        z_bg_features_dyn,
                    ) = self.attribute_dyn_module.sample_with_positions(
                        z_dyn,
                        z_scale_v,
                        z_obj_on_v,
                        z_depth_v,
                        z_features_v,
                        z_bg_features_v,
                        steps=num_steps,
                        deterministic=deterministic,
                    )
        else:
            if position_intervention is not None:
                raise ValueError(
                    "position_intervention is only supported by factorized "
                    "position priors"
                )
            dyn_out = self.dyn_module.sample(
                z_v, z_scale_v, z_obj_on_v, z_depth_v,
                z_features_v, z_bg_features_v,
                steps=num_steps, deterministic=deterministic
            )
            z_dyn, z_scale_dyn, z_obj_on_dyn, z_depth_dyn, z_features_dyn, z_bg_features_dyn = dyn_out
        # Keep returned latent rollouts canonical even when decode=False.
        if not self.use_transparency:
            z_obj_on_dyn = torch.ones_like(z_obj_on_dyn)
        if not self.use_depth:
            z_depth_dyn = torch.zeros_like(z_depth_dyn)
        if return_z:
            z_ids = 1 + torch.arange(z_dyn.shape[2], device=z_dyn.device)  # num_particles, ids start from 1
            z_ids = z_ids[None, None, :].repeat(z_dyn.shape[0], z_dyn.shape[1], 1)  # [bs, T, n_particles]
            if detach_z:
                z_out = {'z_pos': z_dyn.detach(), 'z_scale': z_scale_dyn.detach(), 'z_obj_on': z_obj_on_dyn.detach(),
                         'z_depth': z_depth_dyn.detach(), 'z_features': z_features_dyn.detach(),
                         'z_bg_features': z_bg_features_dyn.detach(), 'z_ids': z_ids}
            else:
                z_out = {'z_pos': z_dyn, 'z_scale': z_scale_dyn, 'z_obj_on': z_obj_on_dyn,
                         'z_depth': z_depth_dyn, 'z_features': z_features_dyn,
                         'z_bg_features': z_bg_features_dyn, 'z_ids': z_ids}
        if not decode:
            if return_z:
                return None, z_out
            return rec
        # decode
        z_dyn = z_dyn[:, -num_steps:].reshape(-1, *z_dyn.shape[2:])
        z_features_dyn = z_features_dyn[:, -num_steps:].reshape(-1, *z_features_dyn.shape[2:])
        z_bg_features_dyn = z_bg_features_dyn[:, -num_steps:].reshape(-1, *z_bg_features_dyn.shape[2:])
        z_obj_on_dyn = z_obj_on_dyn[:, -num_steps:].reshape(-1, *z_obj_on_dyn.shape[2:])
        z_depth_dyn = z_depth_dyn[:, -num_steps:].reshape(-1, *z_depth_dyn.shape[2:])
        z_scale_dyn = z_scale_dyn[:, -num_steps:].reshape(-1, *z_scale_dyn.shape[2:])
        dec_out = self.decode_all(z_dyn, z_features_dyn, z_bg_features_dyn, z_obj_on_dyn,
                                  z_depth=z_depth_dyn, z_scale=z_scale_dyn)
        rec_dyn = dec_out['rec']
        rec_dyn = rec_dyn.reshape(batch_size, -1, *rec_dyn.shape[1:])
        rec = torch.cat([rec, rec_dyn], dim=1)
        assert timestep_horizon_all == rec.shape[1], "prediction and gt frames shape don't match"
        if return_z:
            return rec, z_out
        return rec

    def fg_sequential_latent(self, x, deterministic=False, x_prior=None, warmup=False, noisy=False, reshape=True,
                             train_prior=False, num_static_frames=4):
        """
        NOT USED- REMOVE IN FINAL VERSION
        sequential encoding (+ object decoding) per-timestep, for tracking purposes
        reshape: whether to reshape to [bs * timestep_horizon, ...]
        train_prior: should the prior (proposal) keypoints have gradients
        num_static_frames: the number of frames that are optimized w.r.t the constant prior and not the dynamics
                            (burn-in frames)
        here, we are first getting all the latents and then match particles based on latent similarity
        """
        # x: [bs, T + 1, ...]
        batch_size, timestep_horizon = x.size(0), x.size(1)
        x_in = x.reshape(-1, *x.shape[2:])
        num_static_frames = min(num_static_frames, timestep_horizon)
        if x_prior is None:
            x_prior = x_in
        else:
            x_prior = x_prior.reshape(-1, *x_prior.shape[2:])
        filtering_heuristic = self.filtering_heuristic
        kp_p = self.fg_module.encode_prior(x_in, x_prior=x_prior,
                                           filtering_heuristic=filtering_heuristic)  # [bs * (T + 1), n_kp_p, 2]
        kp_p = kp_p if train_prior else (0.0 * kp_p + kp_p.detach())  # 0.0 * kp_p for distributed training
        kp_init = kp_p
        if self.filtering_heuristic == 'none':
            # n_kp_prior -> n_kp_enc
            kp_init = self.fg_module.particle_mixer(x_in, kp_init)
        # refinement_iter = not (warmup or noisy)
        fg_dict = self.fg_module.encode_all(x_in, deterministic=deterministic, warmup=warmup, noisy=noisy,
                                            kp_init=kp_init, refinement_iter=True)
        kp_p = kp_p.detach()  # freeze w.r.t to kl-divergence
        mu = fg_dict['mu'].view(batch_size, timestep_horizon, *fg_dict['mu'].shape[1:])
        logvar = fg_dict['logvar'].view(batch_size, timestep_horizon, *fg_dict['logvar'].shape[1:])
        z_base = fg_dict['z_base'].view(batch_size, timestep_horizon, *fg_dict['z_base'].shape[1:])
        z = fg_dict['z'].view(batch_size, timestep_horizon, *fg_dict['z'].shape[1:])
        mu_offset = fg_dict['mu_offset'].view(batch_size, timestep_horizon, *fg_dict['mu_offset'].shape[1:])
        logvar_offset = fg_dict['logvar_offset'].view(batch_size, timestep_horizon, *fg_dict['logvar_offset'].shape[1:])
        mu_features = fg_dict['mu_features'].view(batch_size, timestep_horizon, *fg_dict['mu_features'].shape[1:])
        logvar_features = fg_dict['logvar_features'].view(batch_size, timestep_horizon,
                                                          *fg_dict['logvar_features'].shape[1:])
        z_features = fg_dict['z_features'].view(batch_size, timestep_horizon, *fg_dict['z_features'].shape[1:])
        cropped_objects = fg_dict['cropped_objects'].view(batch_size, timestep_horizon,
                                                          *fg_dict['cropped_objects'].shape[1:])
        obj_on_a = fg_dict['obj_on_a'].view(batch_size, timestep_horizon, *fg_dict['obj_on_a'].shape[1:])
        obj_on_b = fg_dict['obj_on_b'].view(batch_size, timestep_horizon, *fg_dict['obj_on_b'].shape[1:])
        z_obj_on = fg_dict['obj_on'].view(batch_size, timestep_horizon, *fg_dict['obj_on'].shape[1:])
        mu_depth = fg_dict['mu_depth'].view(batch_size, timestep_horizon, *fg_dict['mu_depth'].shape[1:])
        logvar_depth = fg_dict['logvar_depth'].view(batch_size, timestep_horizon, *fg_dict['logvar_depth'].shape[1:])
        z_depth = fg_dict['z_depth'].view(batch_size, timestep_horizon, *fg_dict['z_depth'].shape[1:])
        mu_scale = fg_dict['mu_scale'].view(batch_size, timestep_horizon, *fg_dict['mu_scale'].shape[1:])
        logvar_scale = fg_dict['logvar_scale'].view(batch_size, timestep_horizon, *fg_dict['logvar_scale'].shape[1:])
        z_scale = fg_dict['z_scale'].view(batch_size, timestep_horizon, *fg_dict['z_scale'].shape[1:])

        # initialize lists to collect all outputs
        mus, logvars, zs, z_bases = [mu[:, 0]], [logvar[:, 0]], [z[:, 0]], [z_base[:, 0]]
        mu_offsets, logvar_offsets = [mu_offset[:, 0]], [logvar_offset[:, 0]]
        mu_featuress, logvar_featuress, z_featuress = [mu_features[:, 0]], [logvar_features[:, 0]], [z_features[:, 0]]
        cropped_objectss = [cropped_objects[:, 0]]
        obj_on_as, obj_on_bs, z_obj_ons = [obj_on_a[:, 0]], [obj_on_b[:, 0]], [z_obj_on[:, 0]]
        mu_depths, logvar_depths, z_depths = [mu_depth[:, 0]], [logvar_depth[:, 0]], [z_depth[:, 0]]
        mu_scales, logvar_scales, z_scales = [mu_scale[:, 0]], [logvar_scale[:, 0]], [z_scale[:, 0]]

        for i in range(1, timestep_horizon):
            # tracking, iterative latent matching
            with torch.no_grad():
                # previous particle features
                prev_mu = z_bases[-1] + mu_offsets[-1]
                candid_mu = z_base[:, i] + mu_offset[:, i]
                # previous_features = torch.cat(
                #     [prev_mu, mu_scales[-1], mu_depths[-1], z_obj_ons[-1].unsqueeze(-1), mu_featuress[-1]], dim=-1)
                previous_features = torch.cat(
                    [prev_mu, self._scale_norm_from_logits(mu_scales[-1])], dim=-1)
                # [batch_size, n_kp_1, features_dim]
                # candidate_features = torch.cat(
                #     [candid_mu, mu_scale[:, i], mu_depth[:, i], z_obj_on[:, i].unsqueeze(-1), mu_features[:, i]],
                #     dim=-1)
                candidate_features = torch.cat(
                    [candid_mu, self._scale_norm_from_logits(mu_scale[:, i])], dim=-1)
                # [batch_size, n_kp_2, features_dim]
                # (n_kp_1 = n_kp_2, but for clarity)
                # calculate cost
                # TODO: weighted chamfer-kl cost? with kl_balance for features
                cost = (previous_features.unsqueeze(2) - candidate_features.unsqueeze(1)) ** 2
                # [batch_size, n_kp_1, n_kp_2, features_dim]
                # aggregate cost
                cost = cost.sum(-1)  # [batch_size, n_kp_1, n_kp_2]
                # get min idx
                min_idx = cost.min(dim=-1)[1]  # [batch_size, n_kp_1]

            batch_idx = torch.arange(batch_size, device=x.device)[:, None]

            mus.append(mu[batch_idx, i, min_idx])
            logvars.append(logvar[batch_idx, i, min_idx])
            z_bases.append(z_base[batch_idx, i, min_idx])
            zs.append(z[batch_idx, i, min_idx])
            mu_offsets.append(mu_offset[batch_idx, i, min_idx])
            logvar_offsets.append(logvar_offset[batch_idx, i, min_idx])
            mu_featuress.append(mu_features[batch_idx, i, min_idx])
            logvar_featuress.append(logvar_features[batch_idx, i, min_idx])
            z_featuress.append(z_features[batch_idx, i, min_idx])
            cropped_objectss.append(cropped_objects[batch_idx, i, min_idx])
            obj_on_as.append(obj_on_a[batch_idx, i, min_idx])
            obj_on_bs.append(obj_on_b[batch_idx, i, min_idx])
            z_obj_ons.append(z_obj_on[batch_idx, i, min_idx])
            mu_depths.append(mu_depth[batch_idx, i, min_idx])
            logvar_depths.append(logvar_depth[batch_idx, i, min_idx])
            z_depths.append(z_depth[batch_idx, i, min_idx])
            mu_scales.append(mu_scale[batch_idx, i, min_idx])
            logvar_scales.append(logvar_scale[batch_idx, i, min_idx])
            z_scales.append(z_scale[batch_idx, i, min_idx])

        # pad the kp proposals (prior) tensor, only care about t=[0, num_static_frames]
        # num_pad = len(mus) - kp_p.shape[1]
        # if num_pad > 0:
        #     kp_p_pad = kp_p[:, -1:].detach()
        #     kp_p = torch.cat([kp_p, kp_p_pad.repeat(1, num_pad, 1, 1)], dim=1)
        kp_ps = kp_p
        mus = torch.stack(mus, dim=1)
        logvars = torch.stack(logvars, dim=1)
        z_bases = torch.stack(z_bases, dim=1)
        zs = torch.stack(zs, dim=1)
        mu_offsets = torch.stack(mu_offsets, dim=1)
        logvar_offsets = torch.stack(logvar_offsets, dim=1)
        mu_featuress = torch.stack(mu_featuress, dim=1)
        logvar_featuress = torch.stack(logvar_featuress, dim=1)
        z_featuress = torch.stack(z_featuress, dim=1)
        cropped_objectss = torch.stack(cropped_objectss, dim=1)
        obj_on_as = torch.stack(obj_on_as, dim=1)
        obj_on_bs = torch.stack(obj_on_bs, dim=1)
        z_obj_ons = torch.stack(z_obj_ons, dim=1)
        mu_depths = torch.stack(mu_depths, dim=1)
        logvar_depths = torch.stack(logvar_depths, dim=1)
        z_depths = torch.stack(z_depths, dim=1)
        mu_scales = torch.stack(mu_scales, dim=1)
        logvar_scales = torch.stack(logvar_scales, dim=1)
        z_scales = torch.stack(z_scales, dim=1)

        # decode
        # reshape to [bs * timestep_horizon, ...]
        zs_dec = zs.view(-1, *zs.shape[2:])
        z_featuress_dec = z_featuress.view(-1, *z_featuress.shape[2:])
        z_obj_ons_dec = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
        z_depths_dec = z_depths.view(-1, *z_depths.shape[2:])
        z_scales_dec = z_scales.view(-1, *z_scales.shape[2:])
        recenter_bg = self._recenter_background_reference(zs_dec.shape[0], zs_dec.device, zs_dec.dtype)
        decoder_out = self.fg_module.decode_all(
            zs_dec, z_featuress_dec, z_obj_ons_dec, z_depths_dec, noisy=noisy,
            z_scale=z_scales_dec, recenter_bg=recenter_bg
        )
        dec_objectss = decoder_out['dec_objects']
        dec_objects_transs = decoder_out['dec_objects_trans']
        bg_masks = decoder_out['bg_mask']
        alpha_maskss = decoder_out['alpha_masks']

        if reshape:
            # reshape to [bs * timestep_horizon, ...]
            # kp_ps = kp_ps.view(-1, *kp_ps.shape[2:])
            mus = mus.view(-1, *mus.shape[2:])
            logvars = logvars.view(-1, *logvars.shape[2:])
            z_bases = z_bases.view(-1, *z_bases.shape[2:])
            zs = zs.view(-1, *zs.shape[2:])
            mu_offsets = mu_offsets.view(-1, *mu_offsets.shape[2:])
            logvar_offsets = logvar_offsets.view(-1, *logvar_offsets.shape[2:])
            mu_featuress = mu_featuress.view(-1, *mu_featuress.shape[2:])
            logvar_featuress = logvar_featuress.view(-1, *logvar_featuress.shape[2:])
            z_featuress = z_featuress.view(-1, *z_featuress.shape[2:])
            cropped_objectss = cropped_objectss.view(-1, *cropped_objectss.shape[2:])
            obj_on_as = obj_on_as.view(-1, *obj_on_as.shape[2:])
            obj_on_bs = obj_on_bs.view(-1, *obj_on_bs.shape[2:])
            z_obj_ons = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
            mu_depths = mu_depths.view(-1, *mu_depths.shape[2:])
            logvar_depths = logvar_depths.view(-1, *logvar_depths.shape[2:])
            z_depths = z_depths.view(-1, *z_depths.shape[2:])
            mu_scales = mu_scales.view(-1, *mu_scales.shape[2:])
            logvar_scales = logvar_scales.view(-1, *logvar_scales.shape[2:])
            z_scales = z_scales.view(-1, *z_scales.shape[2:])
        else:
            # reshape to [bs, timestep_horizon, ...]
            bg_masks = bg_masks.view(-1, timestep_horizon, *bg_masks.shape[1:])
            dec_objectss = dec_objectss.view(-1, timestep_horizon, *dec_objectss.shape[1:])
            dec_objects_transs = dec_objects_transs.view(-1, timestep_horizon, *dec_objects_transs.shape[1:])
            alpha_maskss = alpha_maskss.view(-1, timestep_horizon, *alpha_maskss.shape[1:])

        output_dict = {'kp_p': kp_ps, 'mu': mus, 'logvar': logvars, 'z_base': z_bases, 'z': zs, 'mu_offset': mu_offsets,
                       'logvar_offset': logvar_offsets, 'mu_features': mu_featuress,
                       'logvar_features': logvar_featuress, 'z_features': z_featuress, 'bg_mask': bg_masks,
                       'cropped_objects_original': cropped_objectss, 'obj_on_a': obj_on_as, 'obj_on_b': obj_on_bs,
                       'obj_on': z_obj_ons, 'dec_objects_original': dec_objectss, 'dec_objects': dec_objects_transs,
                       'mu_depth': mu_depths, 'logvar_depth': logvar_depths, 'z_depth': z_depths, 'mu_scale': mu_scales,
                       'logvar_scale': logvar_scales, 'z_scale': z_scales, 'alpha_masks': alpha_maskss}
        return output_dict

    def fg_sequential_opt(self, x, deterministic=False, x_prior=None, warmup=False, noisy=False, reshape=True,
                          train_prior=False, num_static_frames=4, continuation_state=None, recenter_bg=None,
                          offset_scale=1.0, proposal_context_indices=None,
                          proposal_context_aggregate="pool_nms",
                          proposal_context_scale_source="selected_context",
                          sequence_indices=None,
                          continuation_refinement_iter=True):
        """
        sequential encoding (+ object decoding) per-timestep, for tracking purposes
        reshape: whether to reshape to [bs * timestep_horizon, ...]
        train_prior: should the prior (proposal) keypoints have gradients
        num_static_frames: the number of frames that are optimized w.r.t the constant prior and not the dynamics
                            (burn-in frames)
        """
        # x: [bs, T + 1, ...]
        batch_size, timestep_horizon = x.size(0), x.size(1)
        if sequence_indices is None:
            sequence_indices = list(range(batch_size))
        elif torch.is_tensor(sequence_indices):
            sequence_indices = sequence_indices.detach().cpu().reshape(-1).tolist()
        else:
            sequence_indices = list(sequence_indices)
        if len(sequence_indices) != batch_size:
            raise ValueError(
                "sequence_indices must contain one value per video; got "
                f"{len(sequence_indices)} for batch size {batch_size}"
            )

        def finite_context(timestep):
            return {
                "video_indices": sequence_indices,
                "timestep": int(timestep),
            }

        def check_position_and_scale(fg_output, timestep):
            context = finite_context(timestep)
            for tensor_name, value in (
                ("position means", fg_output['z_base'] + fg_output['mu_offset']),
                ("sampled positions", fg_output['z']),
                ("scale means", fg_output['mu_scale']),
                ("sampled scales", fg_output['z_scale']),
            ):
                check_tracking_tensor(
                    value,
                    tensor_name=tensor_name,
                    timestep=context["timestep"],
                    video_indices=context["video_indices"],
                )
        if x_prior is None:
            x_prior = x

        if continuation_state is not None:
            kp_init = continuation_state['kp_init']
            cropped_objects_prev = continuation_state['cropped_objects_prev']
            scale_prev = continuation_state['scale_prev']
            scale_reference = continuation_state.get('scale_reference')
            scale_static_override = (
                scale_prev.detach()
                if self.use_scale and _scale_mode_uses_proposal_static_scale(self._resolve_scale_mode())
                else None
            )
            if _scale_mode_uses_proposal_framewise_residual(
                self._resolve_scale_mode()
            ):
                if scale_reference is None:
                    scale_reference = scale_prev.detach()
                else:
                    scale_reference = scale_reference.detach()

            fg_dict = self.fg_module.encode_all(
                x[:, 0], deterministic=deterministic, 
                warmup=warmup, noisy=noisy,
                kp_init=kp_init,
                refinement_iter=bool(continuation_refinement_iter),
                cropped_objects_prev=cropped_objects_prev, 
                scale_prev=scale_prev,
                scale_override=scale_static_override,
                scale_reference=scale_reference,
                offset_scale=offset_scale,
                sample_position=not deterministic,
                use_mean_for_features=self._use_mean_tracking(),
                finite_context=finite_context(0),
            )

        else:
            num_static_frames = min(num_static_frames, timestep_horizon)
            scale_static_override = None
            scale_reference = None
            proposal_context_indices = self._normalize_proposal_context_indices(
                proposal_context_indices, timestep_horizon
            )
            
            # prior keypoints proposal generation from static frames
            filtering_heuristic = self.filtering_heuristic
            prior_selection_method = self.prior_proposal_selection_method
            if (
                self.proposal_type == "patch"
                and not is_legacy_proposal_selection(prior_selection_method)
            ):
                x_static = x[:, :num_static_frames].reshape(-1, *x.shape[2:])
                x_prior_static = x_prior[:, :num_static_frames].reshape(-1, *x_prior.shape[2:])
                kp_p, prior_indices, prior_weights, _, var_dense, proposal_aux = (
                    self._select_dense_proposals_for_frames(
                        x_static,
                        x_prior_static,
                        k=self.n_kp_prior,
                        method=prior_selection_method,
                    )
                )
                var_kp_p = self._gather_dense_values(var_dense, prior_indices)
                proposal_aux = {
                    **proposal_aux,
                    "prior_selected_indices": prior_indices,
                    "prior_selection_method": prior_selection_method,
                }
                if prior_weights is not None:
                    proposal_aux = {
                        **proposal_aux,
                        "prior_selection_weights": prior_weights,
                    }
            else:
                kp_p, var_kp_p, proposal_aux = self.fg_module.encode_prior(
                    x[:, :num_static_frames].reshape(-1, *x.shape[2:]),
                    x_prior=x_prior[:, :num_static_frames].reshape(-1, *x_prior.shape[2:]),
                    filtering_heuristic=filtering_heuristic,
                    return_var=True,
                    return_aux=True,
                )
            kp_p = kp_p.reshape(batch_size, num_static_frames, *kp_p.shape[1:])  # [bs, n_stat_frames, n_kp_p, 2]
            var_kp_p = var_kp_p.reshape(batch_size, num_static_frames, *var_kp_p.shape[1:])
            kp_p = kp_p if train_prior else (0.0 * kp_p + kp_p.detach())  # 0.0 * kp_p for distributed training
            var_kp_p = var_kp_p if train_prior else (0.0 * var_kp_p + var_kp_p.detach())
            
            if proposal_context_indices is not None:
                kp_init, indices, weights, proposal_aux = (
                    self._select_context_dense_proposals_for_frames(
                        x,
                        x_prior,
                        proposal_context_indices,
                        aggregate=proposal_context_aggregate,
                        scale_source=proposal_context_scale_source,
                    )
                )
                kp_init = kp_init if train_prior else (0.0 * kp_init + kp_init.detach())
            elif self._proposal_selection_enabled():
                if self.proposal_type == "patch":
                    kp_init, indices, weights, _, _, proposal_aux = self._select_dense_proposals_for_frames(
                        x[:, 0], x_prior[:, 0]
                    )
                else:
                    kp_init, indices, weights = self._select_dense_proposals(kp_p[:, 0], var_kp_p[:, 0])
                    proposal_aux = {**proposal_aux, "selected_indices": indices}
                    if weights is not None:
                        proposal_aux = {**proposal_aux, "selection_weights": weights}
                kp_init = kp_init if train_prior else (0.0 * kp_init + kp_init.detach())
            else:
                kp_init = kp_p[:, 0]  # first timestep
                if self.filtering_heuristic == 'none':
                    # n_kp_prior -> n_kp_enc
                    kp_init = self.fg_module.particle_mixer(x[:, 0], kp_init)
            proposal_scale = self._proposal_static_scale(
                proposal_aux, batch_size, timestep_horizon, num_static_frames
            )
            if _scale_mode_uses_proposal_framewise_residual(
                self._resolve_scale_mode()
            ):
                scale_reference = proposal_scale
            else:
                scale_static_override = proposal_scale
            fg_dict = self.fg_module.encode_all(x[:, 0], deterministic=deterministic, warmup=warmup, noisy=noisy,
                                                kp_init=kp_init, refinement_iter=True,
                                                scale_override=scale_static_override,
                                                scale_reference=scale_reference,
                                                offset_scale=offset_scale,
                                                sample_position=self._sample_position_for_frame(
                                                    0, deterministic, num_static_frames
                                                ),
                                                use_mean_for_features=self._use_mean_tracking(),
                                                finite_context=finite_context(0))
            
            kp_p = kp_p.detach()  # freeze w.r.t to kl-divergence
        
        check_position_and_scale(fg_dict, 0)
        mu = fg_dict['mu']
        logvar = fg_dict['logvar']

        z_base = fg_dict['z_base']
        z = fg_dict['z']

        mu_offset = fg_dict['mu_offset']
        logvar_offset = fg_dict['logvar_offset']

        mu_features = fg_dict['mu_features']
        logvar_features = fg_dict['logvar_features']
        z_features = fg_dict['z_features']

        cropped_objects = fg_dict['cropped_objects']

        obj_on_a = fg_dict['obj_on_a']
        obj_on_b = fg_dict['obj_on_b']
        z_obj_on = fg_dict['obj_on']

        mu_depth = fg_dict['mu_depth']
        logvar_depth = fg_dict['logvar_depth']
        z_depth = fg_dict['z_depth']
        
        mu_scale = fg_dict['mu_scale']
        logvar_scale = fg_dict['logvar_scale']
        z_scale = fg_dict['z_scale']

        # initialize lists to collect all outputs
        mus, logvars, zs, z_bases = [mu], [logvar], [z], [z_base]
        mu_offsets, logvar_offsets = [mu_offset], [logvar_offset]
        mu_featuress, logvar_featuress, z_featuress = [mu_features], [logvar_features], [z_features]
        cropped_objectss = [cropped_objects]
        obj_on_as, obj_on_bs, z_obj_ons = [obj_on_a], [obj_on_b], [z_obj_on]
        mu_depths, logvar_depths, z_depths = [mu_depth], [logvar_depth], [z_depth]
        mu_scales, logvar_scales, z_scales = [mu_scale], [logvar_scale], [z_scale]

        for i in range(1, timestep_horizon):
            # tracking, search for mu_tot in the area of the previous mu
            if self._use_mean_tracking():
                mu_prev = (z_bases[-1] + mu_offsets[-1]).detach()
            else:
                mu_prev = zs[-1].detach()
            cropped_objects_prev = cropped_objectss[-1].detach()
            cropped_objects_prev = cropped_objects_prev.view(-1, *cropped_objects_prev.shape[2:])
            mu_scale_prev = (
                scale_static_override.detach()
                if scale_static_override is not None
                else z_scales[-1].detach()
            )
            kp_init_i = mu_prev
            if self.proposal_selection_method in ("soft_assignment", "soft", "sinkhorn_soft_assignment"):
                kp_init_i, _, _, _, _, _ = self._select_dense_proposals_for_frames(
                    x[:, i], x_prior[:, i], queries=mu_prev
                )
                kp_init_i = kp_init_i if train_prior else (0.0 * kp_init_i + kp_init_i.detach())
            fg_dict = self.fg_module.encode_all(x[:, i], deterministic=deterministic, warmup=warmup,
                                                noisy=noisy, kp_init=kp_init_i,
                                                cropped_objects_prev=cropped_objects_prev, scale_prev=mu_scale_prev,
                                                scale_override=scale_static_override,
                                                scale_reference=scale_reference,
                                                refinement_iter=False, offset_scale=offset_scale,
                                                sample_position=self._sample_position_for_frame(
                                                    i, deterministic, num_static_frames
                                                ),
                                                use_mean_for_features=self._use_mean_tracking(),
                                                finite_context=finite_context(i))
            check_position_and_scale(fg_dict, i)
            mu = fg_dict['mu']
            logvar = fg_dict['logvar']
            z_base = fg_dict['z_base']
            z = fg_dict['z']
            mu_offset = fg_dict['mu_offset']
            logvar_offset = fg_dict['logvar_offset']
            mu_features = fg_dict['mu_features']
            logvar_features = fg_dict['logvar_features']
            z_features = fg_dict['z_features']
            cropped_objects = fg_dict['cropped_objects']
            obj_on_a = fg_dict['obj_on_a']
            obj_on_b = fg_dict['obj_on_b']
            z_obj_on = fg_dict['obj_on']
            mu_depth = fg_dict['mu_depth']
            logvar_depth = fg_dict['logvar_depth']
            z_depth = fg_dict['z_depth']
            mu_scale = fg_dict['mu_scale']
            logvar_scale = fg_dict['logvar_scale']
            z_scale = fg_dict['z_scale']

            mus.append(mu)
            logvars.append(logvar)
            z_bases.append(z_base)
            zs.append(z)
            mu_offsets.append(mu_offset)
            logvar_offsets.append(logvar_offset)
            mu_featuress.append(mu_features)
            logvar_featuress.append(logvar_features)
            z_featuress.append(z_features)
            cropped_objectss.append(cropped_objects)
            obj_on_as.append(obj_on_a)
            obj_on_bs.append(obj_on_b)
            z_obj_ons.append(z_obj_on)
            mu_depths.append(mu_depth)
            logvar_depths.append(logvar_depth)
            z_depths.append(z_depth)
            mu_scales.append(mu_scale)
            logvar_scales.append(logvar_scale)
            z_scales.append(z_scale)

        # pad the kp proposals (prior) tensor, only care about t=[0, num_static_frames]
        # Only needed when we generated prior proposals (continuation_state is None)
        if continuation_state is None:
            num_pad = len(mus) - kp_p.shape[1]
            if num_pad > 0:
                kp_p_pad = kp_p[:, -1:].detach()
                kp_p = torch.cat([kp_p, kp_p_pad.repeat(1, num_pad, 1, 1)], dim=1)
            kp_ps = kp_p
        else:
            # No prior proposals when using continuation state
            kp_ps = None
            proposal_aux = None
        
        mus = torch.stack(mus, dim=1)
        logvars = torch.stack(logvars, dim=1)
        z_bases = torch.stack(z_bases, dim=1)
        zs = torch.stack(zs, dim=1)
        mu_offsets = torch.stack(mu_offsets, dim=1)
        logvar_offsets = torch.stack(logvar_offsets, dim=1)
        mu_featuress = torch.stack(mu_featuress, dim=1)
        logvar_featuress = torch.stack(logvar_featuress, dim=1)
        z_featuress = torch.stack(z_featuress, dim=1)
        cropped_objectss = torch.stack(cropped_objectss, dim=1)
        obj_on_as = torch.stack(obj_on_as, dim=1)
        obj_on_bs = torch.stack(obj_on_bs, dim=1)
        z_obj_ons = torch.stack(z_obj_ons, dim=1)
        mu_depths = torch.stack(mu_depths, dim=1)
        logvar_depths = torch.stack(logvar_depths, dim=1)
        z_depths = torch.stack(z_depths, dim=1)
        mu_scales = torch.stack(mu_scales, dim=1)
        logvar_scales = torch.stack(logvar_scales, dim=1)
        z_scales = torch.stack(z_scales, dim=1)

        # decode
        # reshape to [bs * timestep_horizon, ...]
        zs_dec = zs.view(-1, *zs.shape[2:])
        z_featuress_dec = z_featuress.view(-1, *z_featuress.shape[2:])
        z_obj_ons_dec = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
        z_depths_dec = z_depths.view(-1, *z_depths.shape[2:])
        z_scales_dec = z_scales.view(-1, *z_scales.shape[2:])
        decoder_out = self.fg_module.decode_all(
            zs_dec, z_featuress_dec, z_obj_ons_dec, z_depths_dec, noisy=noisy,
            z_scale=z_scales_dec, recenter_bg=recenter_bg
        )
        dec_objectss = decoder_out['dec_objects']
        dec_objects_transs = decoder_out['dec_objects_trans']
        bg_masks = decoder_out['bg_mask']
        alpha_maskss = decoder_out['alpha_masks']

        if reshape:
            continuation_kp = (
                z_bases[:, -1] + mu_offsets[:, -1]
                if self._use_mean_tracking()
                else zs[:, -1]
            )
            continuation_scale = (
                mu_scales[:, -1]
                if scale_static_override is not None
                else z_scales[:, -1]
            )
            
            continuation_state_out = {
                'kp_init': continuation_kp,
                'cropped_objects_prev': cropped_objectss[:, -1].reshape(-1, *cropped_objectss.shape[3:]),  # Last frame's cropped patches [B*n_kp, C, H, W] - FLATTENED
                'scale_prev': continuation_scale,  # Last frame's scale [B, n_kp, 2]
                'scale_reference': scale_reference,
                'z_features_prev': z_featuress[:, -1]  # Last frame's features [B, n_kp, feature_dim]
            }

            # reshape to [bs * timestep_horizon, ...]
            if kp_ps is not None:
                kp_ps = kp_ps.view(-1, *kp_ps.shape[2:])
            mus = mus.view(-1, *mus.shape[2:])
            logvars = logvars.view(-1, *logvars.shape[2:])
            z_bases = z_bases.view(-1, *z_bases.shape[2:])
            zs = zs.view(-1, *zs.shape[2:])
            mu_offsets = mu_offsets.view(-1, *mu_offsets.shape[2:])
            logvar_offsets = logvar_offsets.view(-1, *logvar_offsets.shape[2:])
            mu_featuress = mu_featuress.view(-1, *mu_featuress.shape[2:])
            logvar_featuress = logvar_featuress.view(-1, *logvar_featuress.shape[2:])
            z_featuress = z_featuress.view(-1, *z_featuress.shape[2:])
            cropped_objectss = cropped_objectss.view(-1, *cropped_objectss.shape[2:])
            obj_on_as = obj_on_as.view(-1, *obj_on_as.shape[2:])
            obj_on_bs = obj_on_bs.view(-1, *obj_on_bs.shape[2:])
            z_obj_ons = z_obj_ons.view(-1, *z_obj_ons.shape[2:])
            mu_depths = mu_depths.view(-1, *mu_depths.shape[2:])
            logvar_depths = logvar_depths.view(-1, *logvar_depths.shape[2:])
            z_depths = z_depths.view(-1, *z_depths.shape[2:])
            mu_scales = mu_scales.view(-1, *mu_scales.shape[2:])
            logvar_scales = logvar_scales.view(-1, *logvar_scales.shape[2:])
            z_scales = z_scales.view(-1, *z_scales.shape[2:])

        else:
            # reshape to [bs, timestep_horizon, ...]
            bg_masks = bg_masks.view(-1, timestep_horizon, *bg_masks.shape[1:])
            dec_objectss = dec_objectss.view(-1, timestep_horizon, *dec_objectss.shape[1:])
            dec_objects_transs = dec_objects_transs.view(-1, timestep_horizon, *dec_objects_transs.shape[1:])
            alpha_maskss = alpha_maskss.view(-1, timestep_horizon, *alpha_maskss.shape[1:])
            continuation_scale = (
                mu_scales[:, -1]
                if scale_static_override is not None
                else z_scales[:, -1]
            )

            continuation_state_out = {
                'kp_init': zs[:, -1],  # Last frame's total positions [B, n_kp, 2]
                'cropped_objects_prev': cropped_objectss[:, -1].reshape(-1, *cropped_objectss.shape[3:]),  # Last frame's cropped patches [B*n_kp, C, H, W] - FLATTENED
                'scale_prev': continuation_scale,  # Last frame's scale [B, n_kp, 2]
                'scale_reference': scale_reference,
                'z_features_prev': z_featuress[:, -1]  # Last frame's features [B, n_kp, feature_dim]
            }

        output_dict = {'kp_p': kp_ps, 'mu': mus, 'logvar': logvars, 'z_base': z_bases, 'z': zs, 'mu_offset': mu_offsets,
                       'logvar_offset': logvar_offsets, 'mu_features': mu_featuress,
                       'logvar_features': logvar_featuress, 'z_features': z_featuress, 'bg_mask': bg_masks,
                       'cropped_objects_original': cropped_objectss, 'obj_on_a': obj_on_as, 'obj_on_b': obj_on_bs,
                       'obj_on': z_obj_ons, 'dec_objects_original': dec_objectss, 'dec_objects': dec_objects_transs,
                       'mu_depth': mu_depths, 'logvar_depth': logvar_depths, 'z_depth': z_depths, 'mu_scale': mu_scales,
                       'logvar_scale': logvar_scales, 'z_scale': z_scales, 'alpha_masks': alpha_maskss,
                       "continuation_state": continuation_state_out, "proposal_aux": proposal_aux,
                       "scale_reference": scale_reference}
        return output_dict

    def forward(self, x, deterministic=False, bg_masks_from_fg=False, x_prior=None, warmup=False, noisy=False,
                forward_dyn=True, train_enc_prior=True, num_static_frames=None, continuation_state=None,
                apply_bg_shuffle=False, use_tracking_encoder=None, run_dynamics=None, offset_scale=1.0,
                proposal_context_indices=None, proposal_context_aggregate="pool_nms",
                proposal_context_scale_source="selected_context",
                continuation_refinement_iter=True):
        # x: [bs, T + 1, ...]
        batch_size, timestep_horizon = x.size(0), x.size(1)
        if num_static_frames is None:
            num_static_frames = self.num_static_frames
        num_static_frames = max(
            1, min(int(num_static_frames), timestep_horizon)
        )
        if use_tracking_encoder is None:
            use_tracking_encoder = forward_dyn
        if run_dynamics is None:
            run_dynamics = forward_dyn

        x_in = x.view(-1, *x.shape[2:])  # [bs * T, ...]
        recenter_bg = self._recenter_background_reference(x_in.shape[0], x_in.device, x_in.dtype)
        if use_tracking_encoder:
            # tracking
            fg_dict = self.fg_sequential_opt(x, deterministic=deterministic, x_prior=x_prior, warmup=warmup,
                                             noisy=noisy,
                                             reshape=True, train_prior=train_enc_prior,
                                             num_static_frames=num_static_frames, 
                                             continuation_state=continuation_state, recenter_bg=recenter_bg,
                                             offset_scale=offset_scale,
                                             proposal_context_indices=proposal_context_indices,
                                             proposal_context_aggregate=proposal_context_aggregate,
                                             proposal_context_scale_source=proposal_context_scale_source,
                                             continuation_refinement_iter=continuation_refinement_iter)
        else:
            # framewise
            x_prior_in = x_in if x_prior is None else x_prior.view(-1, *x_prior.shape[2:])
            fg_dict = self.fg_module(x_in, deterministic=deterministic, x_prior=x_prior_in, warmup=warmup, noisy=noisy,
                                     train_prior=train_enc_prior, refinement_iter=True,
                                     recenter_bg=recenter_bg, offset_scale=offset_scale,
                                     proposal_scale_framewise_residual=(
                                         _scale_mode_uses_proposal_framewise_residual(
                                             self._resolve_scale_mode()
                                         )
                                     ))

        # encoder
        kp_p = fg_dict['kp_p']
        mu = fg_dict['mu']
        logvar = fg_dict['logvar']
        z_base = fg_dict['z_base']
        z = fg_dict['z']
        mu_offset = fg_dict['mu_offset']
        logvar_offset = fg_dict['logvar_offset']
        mu_features = fg_dict['mu_features']
        logvar_features = fg_dict['logvar_features']
        z_features = fg_dict['z_features']
        cropped_objects = fg_dict['cropped_objects_original']
        obj_on_a = fg_dict['obj_on_a']
        obj_on_b = fg_dict['obj_on_b']
        z_obj_on = fg_dict['obj_on']
        mu_depth = fg_dict['mu_depth']
        logvar_depth = fg_dict['logvar_depth']
        z_depth = fg_dict['z_depth']
        mu_scale = fg_dict['mu_scale']
        logvar_scale = fg_dict['logvar_scale']
        z_scale = fg_dict['z_scale']
        scale_static_override = None
        if (
            self.use_scale
            and _scale_mode_uses_proposal_static_scale(self._resolve_scale_mode())
            and fg_dict.get('proposal_aux', None) is not None
        ):
            scale_static_override = self._proposal_static_scale(
                fg_dict.get('proposal_aux', None),
                batch_size,
                timestep_horizon,
                num_static_frames,
            )
            mu_scale, logvar_scale, z_scale = self._apply_static_scale_posterior(
                mu_scale,
                logvar_scale,
                z_scale,
                scale_static_override,
                batch_size,
                timestep_horizon,
                deterministic,
            )

        # decoder
        z_features_decode, z_features_static = self._build_decode_features(
            mu_features, z_features, batch_size, timestep_horizon, num_static_frames
        )
        z_scale_decode, z_scale_static = self._build_decode_scales(
            mu_scale, z_scale, batch_size, timestep_horizon, num_static_frames
        )
        content_mode = self._resolve_content_mode()
        scale_mode = self._resolve_scale_mode()
        use_predecoded_fg = (
            content_mode == "framewise_debug" and scale_mode == "framewise_debug"
        )
        if use_predecoded_fg:
            if self.use_fg_derived_bg_mask:
                bg_mask = fg_dict['bg_mask']
            else:
                bg_mask = torch.ones_like(fg_dict['bg_mask'])
            dec_objects = fg_dict['dec_objects_original']
            dec_objects_trans = fg_dict['dec_objects']
            alpha_masks = fg_dict['alpha_masks']
        else:
            fg_dec_dict = self.fg_module.decode_all(
                z, z_features_decode, z_obj_on, z_depth=z_depth, noisy=noisy, z_scale=z_scale_decode,
                recenter_bg=recenter_bg
            )
            dec_objects = fg_dec_dict['dec_objects']
            dec_objects_trans = fg_dec_dict['dec_objects_trans']
            alpha_masks = fg_dec_dict['alpha_masks']
            if self.use_fg_derived_bg_mask:
                bg_mask = fg_dec_dict['bg_mask']
            else:
                bg_mask = torch.ones_like(fg_dec_dict['bg_mask'])

        if self.use_fg_derived_bg_mask:
            if bg_masks_from_fg:
                bg_enc_mask = bg_mask
            else:
                bg_enc_mask = self.get_bg_mask_from_particle_glimpses(z, z_obj_on, mask_size=x_in.shape[-1])
        else:
            bg_enc_mask = None
        bg_dict = self._encode_background(x_in, bg_enc_mask, deterministic)
        mu_bg = bg_dict['mu_bg']
        logvar_bg = bg_dict['logvar_bg']
        z_bg = bg_dict['z_bg']
        z_kp_bg = bg_dict['z_kp']
        z_bg, z_bg_static = self._build_decode_background(
            z_bg,
            batch_size,
            timestep_horizon,
            num_static_frames,
            apply_bg_shuffle=apply_bg_shuffle,
        )
        bg = self._decode_background(z_bg)

        # stitch
        rec = self._compose_bg_fg(bg, dec_objects_trans, bg_mask)

        # dynamics - all but the last timestep
        if run_dynamics:
            if self.uses_factorized_position_prior:
                q_v = (z_base + mu_offset).view(
                    batch_size, timestep_horizon, self.n_kp_enc, 2
                )[:, :-1]
                scale_for_prior = self._resolve_static_scale_for_prior(
                    z_scale_decode,
                    z_scale_static,
                    batch_size,
                    timestep_horizon,
                    num_static_frames,
                )
                content_for_prior = z_features_static
                if content_for_prior is None:
                    content_for_prior = z_features_decode.view(
                        batch_size,
                        timestep_horizon,
                        *z_features_decode.shape[1:],
                    )[:, :num_static_frames].mean(dim=1)
                pair_attributes_for_prior = None
                if getattr(
                    self.position_dyn_module,
                    "requires_pair_attributes",
                    False,
                ):
                    if getattr(
                        self.position_dyn_module,
                        "requires_temporal_pair_attributes",
                        False,
                    ):
                        pair_attributes_for_prior = (
                            self._build_temporal_foreground_pair_attributes(
                                mu_scale,
                                mu_features,
                                mu_depth,
                                obj_on_a,
                                obj_on_b,
                                batch_size,
                                timestep_horizon,
                            )[:, :-1]
                        )
                    else:
                        pair_attributes_for_prior = (
                            self._build_static_foreground_pair_attributes(
                                mu_scale,
                                mu_features,
                                mu_depth,
                                obj_on_a,
                                obj_on_b,
                                batch_size,
                                timestep_horizon,
                                num_static_frames,
                            )
                        )
                environment_tokens = None
                if hasattr(self.position_dyn_module, "encode_environment"):
                    environment_tokens = (
                        self.position_dyn_module.encode_environment(
                            x[:, :num_static_frames],
                            bg_mask.view(
                                batch_size,
                                timestep_horizon,
                                *bg_mask.shape[1:],
                            )[:, :num_static_frames],
                        )
                    )
                position_prior_kwargs = {
                    "scale": scale_for_prior,
                    "content": content_for_prior,
                    "environment_tokens": environment_tokens,
                }
                if pair_attributes_for_prior is not None:
                    position_prior_kwargs["pair_attributes"] = (
                        pair_attributes_for_prior
                    )
                dyn_out = self.position_dyn_module(
                    q_v,
                    **position_prior_kwargs,
                )
                mu_dyn = dyn_out["mu"]
                logvar_dyn = dyn_out["logvar"]
                dynamics_diagnostics = dyn_out.get("diagnostics", {})
                if self.attribute_dyn_module is None:
                    mu_features_dyn = None
                    logvar_features_dyn = None
                    obj_on_a_dyn = None
                    obj_on_b_dyn = None
                    mu_depth_dyn = None
                    logvar_depth_dyn = None
                    mu_scale_dyn = None
                    logvar_scale_dyn = None
                    mu_bg_features_dyn = None
                    logvar_bg_features_dyn = None
                else:
                    # Evaluate p(a_t | m_t, z_<t): attributes end at t - 1,
                    # while position uses the inferred contemporaneous m_t.
                    # Rollout analogously uses the motion-prior sample m_t.
                    q_attr = (z_base + mu_offset).view(
                        batch_size,
                        timestep_horizon,
                        self.n_kp_enc,
                        2,
                    )[:, 1:]
                    scale_attr = z_scale_decode.view(
                        batch_size,
                        timestep_horizon,
                        *z_scale_decode.shape[1:],
                    )[:, :-1]
                    obj_attr = z_obj_on.view(
                        batch_size,
                        timestep_horizon,
                        *z_obj_on.shape[1:],
                    )[:, :-1]
                    depth_attr = z_depth.view(
                        batch_size,
                        timestep_horizon,
                        *z_depth.shape[1:],
                    )[:, :-1]
                    feature_attr = z_features.view(
                        batch_size,
                        timestep_horizon,
                        *z_features.shape[1:],
                    )[:, :-1]
                    bg_attr = z_bg.view(
                        batch_size,
                        timestep_horizon,
                        *z_bg.shape[1:],
                    )[:, :-1]
                    attr_out = self.attribute_dyn_module(
                        q_attr,
                        scale_attr,
                        obj_attr,
                        depth_attr,
                        feature_attr,
                        bg_attr,
                    )
                    mu_features_dyn = attr_out["mu_features"]
                    logvar_features_dyn = attr_out["logvar_features"]
                    obj_on_a_dyn = attr_out["obj_on_a"]
                    obj_on_b_dyn = attr_out["obj_on_b"]
                    mu_depth_dyn = attr_out["mu_depth"]
                    logvar_depth_dyn = attr_out["logvar_depth"]
                    mu_scale_dyn = attr_out["mu_scale"]
                    logvar_scale_dyn = attr_out["logvar_scale"]
                    mu_bg_features_dyn = attr_out["mu_bg_features"]
                    logvar_bg_features_dyn = attr_out[
                        "logvar_bg_features"
                    ]
            else:
                # Legacy all-attribute PINT.
                z_v = z.view(batch_size, timestep_horizon, *z.shape[1:])[:, :-1]
                z_scale_v = z_scale_decode.view(batch_size, timestep_horizon, *z_scale_decode.shape[1:])[:, :-1]
                z_obj_on_v = z_obj_on.view(batch_size, timestep_horizon, *z_obj_on.shape[1:])[:, :-1]
                z_depth_v = z_depth.view(batch_size, timestep_horizon, *z_depth.shape[1:])[:, :-1]
                z_features_v = z_features.view(batch_size, timestep_horizon, *z_features.shape[1:])[:, :-1]
                z_bg_features_v = z_bg.view(batch_size, timestep_horizon, *z_bg.shape[1:])[:, :-1]

                dyn_out = self.dyn_module(
                    z_v, z_scale_v, z_obj_on_v, z_depth_v,
                    z_features_v, z_bg_features_v
                )
                mu_dyn = dyn_out['mu']
                logvar_dyn = dyn_out['logvar']
                mu_features_dyn = dyn_out['mu_features']
                logvar_features_dyn = dyn_out['logvar_features']
                obj_on_a_dyn = dyn_out['obj_on_a']
                obj_on_b_dyn = dyn_out['obj_on_b']
                mu_depth_dyn = dyn_out['mu_depth']
                logvar_depth_dyn = dyn_out['logvar_depth']
                mu_scale_dyn = dyn_out['mu_scale']
                logvar_scale_dyn = dyn_out['logvar_scale']
                mu_bg_features_dyn = dyn_out['mu_bg_features']
                logvar_bg_features_dyn = dyn_out['logvar_bg_features']
                dynamics_diagnostics = {}
        else:
            mu_dyn = None
            logvar_dyn = None

            mu_features_dyn = None
            logvar_features_dyn = None

            obj_on_a_dyn = None
            obj_on_b_dyn = None

            mu_depth_dyn = None
            logvar_depth_dyn = None

            mu_scale_dyn = None
            logvar_scale_dyn = None

            mu_bg_features_dyn = None
            logvar_bg_features_dyn = None
            dynamics_diagnostics = {}

        output_dict = {}
        context_requested = proposal_context_indices is not None
        context_consumed = context_requested and bool(use_tracking_encoder)
        output_dict['context_requested'] = context_requested
        output_dict['context_consumed'] = context_consumed
        output_dict['context_indices'] = (
            []
            if proposal_context_indices is None
            else [int(index) for index in proposal_context_indices]
        )
        output_dict['encoder_branch'] = (
            'tracking' if use_tracking_encoder else 'framewise'
        )
        output_dict['kp_p'] = kp_p
        output_dict['proposal_aux'] = fg_dict.get('proposal_aux', None)
        proposal_aux = output_dict['proposal_aux']
        if proposal_aux is not None:
            for key in (
                "proposal_context_active",
                "proposal_context_kp",
                "proposal_context_indices",
                "proposal_context_selected_frames",
                "proposal_context_selected_context_slots",
                "proposal_context_selected_candidates",
            ):
                if key in proposal_aux:
                    output_dict[key] = proposal_aux[key]
        output_dict['rec'] = rec
        output_dict['mu'] = mu
        output_dict['logvar'] = logvar
        output_dict['z_base'] = z_base
        output_dict['z'] = z
        output_dict['mu_q'] = z_base + mu_offset
        output_dict['z_kp_bg'] = z_kp_bg
        output_dict['mu_offset'] = mu_offset
        output_dict['logvar_offset'] = logvar_offset
        output_dict['mu_features'] = mu_features
        output_dict['logvar_features'] = logvar_features
        output_dict['z_features'] = z_features
        output_dict['z_features_static'] = z_features_static
        output_dict['bg'] = bg
        output_dict['mu_bg'] = mu_bg
        output_dict['logvar_bg'] = logvar_bg
        output_dict['z_bg'] = z_bg
        output_dict['z_bg_static'] = z_bg_static
        # object stuff
        output_dict['cropped_objects_original'] = cropped_objects  # original
        output_dict['obj_on_a'] = obj_on_a
        output_dict['obj_on_b'] = obj_on_b
        output_dict['obj_on'] = z_obj_on
        output_dict['dec_objects_original'] = dec_objects
        output_dict['dec_objects'] = dec_objects_trans
        output_dict['mu_depth'] = mu_depth
        output_dict['logvar_depth'] = logvar_depth
        output_dict['z_depth'] = z_depth
        output_dict['mu_scale'] = mu_scale
        output_dict['logvar_scale'] = logvar_scale
        output_dict['z_scale'] = z_scale
        output_dict['z_scale_decode'] = z_scale_decode
        output_dict['z_scale_static'] = z_scale_static
        output_dict['scale_reference'] = fg_dict.get('scale_reference')
        if self.use_scale:
            mu_scale_seq = mu_scale.view(batch_size, timestep_horizon, *mu_scale.shape[1:])
            z_scale_decode_seq = z_scale_decode.view(batch_size, timestep_horizon, *z_scale_decode.shape[1:])
            output_dict['scale_temporal_var_raw'] = (
                self._scale_norm_from_logits(mu_scale_seq)
                .var(dim=1, unbiased=False)
                .mean()
            )
            output_dict['scale_temporal_var_decode'] = (
                self._scale_norm_from_logits(z_scale_decode_seq)
                .var(dim=1, unbiased=False)
                .mean()
            )
        output_dict['alpha_masks'] = alpha_masks
        # dynamics stuff
        output_dict['mu_dyn'] = mu_dyn
        output_dict['logvar_dyn'] = logvar_dyn
        output_dict['mu_features_dyn'] = mu_features_dyn
        output_dict['logvar_features_dyn'] = logvar_features_dyn
        output_dict['obj_on_a_dyn'] = obj_on_a_dyn
        output_dict['obj_on_b_dyn'] = obj_on_b_dyn
        output_dict['mu_depth_dyn'] = mu_depth_dyn
        output_dict['logvar_depth_dyn'] = logvar_depth_dyn
        output_dict['mu_scale_dyn'] = mu_scale_dyn
        output_dict['logvar_scale_dyn'] = logvar_scale_dyn
        output_dict['mu_bg_dyn'] = mu_bg_features_dyn
        output_dict['logvar_bg_dyn'] = logvar_bg_features_dyn
        output_dict['dynamics_diagnostics'] = dynamics_diagnostics

        # add-on: continuation state if exists
        output_dict['continuation_state'] = fg_dict.get('continuation_state', None)

        return output_dict

    def _calc_proposal_aux_loss(self, proposal_aux, device):
        zero = torch.zeros((), device=device)
        if proposal_aux is None:
            return zero

        loss = zero
        if self.proposal_entropy_loss_weight != 0.0 and proposal_aux.get("entropy", None) is not None:
            loss = loss + self.proposal_entropy_loss_weight * proposal_aux["entropy"].mean()

        if self.proposal_min_mass_loss_weight != 0.0 and proposal_aux.get("area", None) is not None:
            loss_min_mass = F.relu(self.proposal_min_mass - proposal_aux["area"]).mean()
            loss = loss + self.proposal_min_mass_loss_weight * loss_min_mass

        if self.proposal_area_loss_weight != 0.0 and proposal_aux.get("area", None) is not None:
            loss = loss + self.proposal_area_loss_weight * proposal_aux["area"].mean()

        maps = proposal_aux.get("maps", None)
        if self.proposal_overlap_loss_weight != 0.0 and maps is not None and maps.shape[1] > 1:
            maps_flat = maps.flatten(-2)
            maps_flat = maps_flat / maps_flat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            overlap = torch.matmul(maps_flat, maps_flat.transpose(1, 2))
            pair_mask = ~torch.eye(maps.shape[1], device=maps.device, dtype=torch.bool)
            loss_overlap = overlap[:, pair_mask].mean()
            loss = loss + self.proposal_overlap_loss_weight * loss_overlap

        kp = proposal_aux.get("kp", None)
        if self.proposal_diversity_loss_weight != 0.0 and kp is not None and kp.shape[1] > 1:
            dist2 = ((kp.unsqueeze(2) - kp.unsqueeze(1)) ** 2).sum(dim=-1)
            pair_mask = ~torch.eye(kp.shape[1], device=kp.device, dtype=torch.bool)
            loss_diversity = torch.exp(-dist2[:, pair_mask] / 0.04).mean()
            loss = loss + self.proposal_diversity_loss_weight * loss_diversity

        return loss

    def calc_elbo_v2_position(
        self,
        x,
        model_output,
        *,
        beta_dyn,
        beta_dyn_rec,
        beta_rec,
        beta_kl,
        kl_balance,
        warmup,
        noisy,
        num_static,
        dynamic_discount=None,
        recon_loss_type="mse",
        recon_loss_func=None,
    ):
        if recon_loss_type == "vgg":
            if recon_loss_func is None:
                recon_loss_func = VGGDistance(device=x.device)
        else:
            recon_loss_func = calc_reconstruction_loss

        batch_size, sequence_length = x.shape[:2]
        if not (1 <= int(num_static) < sequence_length):
            raise ValueError(
                f"num_static must be in [1, {sequence_length - 1}], got {num_static}"
            )
        x_flat = x.reshape(-1, *x.shape[2:]).contiguous()
        rec_x = model_output["rec"].contiguous()
        if recon_loss_type == "vgg":
            rec_per_frame = recon_loss_func(
                x_flat, rec_x, reduction="none"
            )
        else:
            rec_per_frame = calc_reconstruction_loss(
                x_flat, rec_x, loss_type="mse", reduction="none"
            )
        rec_per_frame = rec_per_frame.view(
            batch_size, sequence_length, -1
        ).sum(dim=-1)

        mu_q = model_output["mu_q"].view(
            batch_size, sequence_length, self.n_kp_enc, 2
        )
        logvar_q = model_output["logvar_offset"].view_as(mu_q)
        mu_p = model_output["mu_dyn"]
        logvar_p = model_output["logvar_dyn"]
        if mu_p is None or logvar_p is None:
            raise RuntimeError(
                "Factorized position ELBO requires position-prior outputs"
            )

        mu_q_future = mu_q[:, num_static:]
        logvar_q_future = logvar_q[:, num_static:]
        mu_p_future = mu_p[:, num_static - 1:]
        logvar_p_future = logvar_p[:, num_static - 1:]
        if mu_q_future.shape != mu_p_future.shape:
            raise RuntimeError(
                "Posterior/prior dynamics alignment mismatch: "
                f"{tuple(mu_q_future.shape)} versus {tuple(mu_p_future.shape)}"
            )

        kl_per_slot = calc_kl_diag_gaussians(
            mu_q_future, logvar_q_future, mu_p_future, logvar_p_future
        )
        kl_per_frame = kl_per_slot.sum(dim=-1)
        future_steps = kl_per_frame.shape[1]
        if dynamic_discount is None:
            discount = torch.ones(
                future_steps, device=x.device, dtype=kl_per_frame.dtype
            )
        else:
            discount = dynamic_discount[:future_steps].to(
                device=x.device, dtype=kl_per_frame.dtype
            )
            if discount.numel() != future_steps:
                raise ValueError(
                    f"Expected {future_steps} dynamics discounts, got {discount.numel()}"
                )
        if self.attribute_dyn_module is not None:
            loss_rec = (
                rec_per_frame[:, :num_static].sum(dim=1)
                + float(beta_dyn_rec)
                * (
                    rec_per_frame[:, num_static:]
                    * discount.unsqueeze(0)
                ).sum(dim=1)
            ).div(float(sequence_length)).mean()
        else:
            loss_rec = rec_per_frame.mean()
        loss_kl_dyn = (
            kl_per_frame * discount.unsqueeze(0)
        ).sum(dim=1).div(discount.sum().clamp_min(1e-8)).mean()

        def discounted_gaussian_attribute(
            posterior_mu,
            posterior_logvar,
            prior_mu,
            prior_logvar,
            *,
            has_slots,
        ):
            if prior_mu is None or prior_logvar is None:
                return torch.zeros(
                    (), device=x.device, dtype=loss_kl_dyn.dtype
                )
            posterior_mu = posterior_mu.view(
                batch_size,
                sequence_length,
                *posterior_mu.shape[1:],
            )[:, num_static:]
            posterior_logvar = posterior_logvar.view(
                batch_size,
                sequence_length,
                *posterior_logvar.shape[1:],
            )[:, num_static:]
            prior_mu = prior_mu[:, num_static - 1 :]
            prior_logvar = prior_logvar[:, num_static - 1 :]
            kl = calc_kl_diag_gaussians(
                posterior_mu,
                posterior_logvar,
                prior_mu,
                prior_logvar,
            )
            if has_slots:
                kl = kl.sum(dim=-1)
            return (
                kl * discount.unsqueeze(0)
            ).sum(dim=1).div(discount.sum().clamp_min(1e-8)).mean()

        loss_kl_dyn_attributes = torch.zeros(
            (), device=x.device, dtype=loss_kl_dyn.dtype
        )
        if self.attribute_dyn_module is not None:
            loss_kl_dyn_attributes = (
                discounted_gaussian_attribute(
                    model_output["mu_features"],
                    model_output["logvar_features"],
                    model_output["mu_features_dyn"],
                    model_output["logvar_features_dyn"],
                    has_slots=True,
                )
                + discounted_gaussian_attribute(
                    model_output["mu_bg"],
                    model_output["logvar_bg"],
                    model_output["mu_bg_dyn"],
                    model_output["logvar_bg_dyn"],
                    has_slots=False,
                )
            )
            if self.attribute_prior_type == "all_native":
                if self.use_scale:
                    loss_kl_dyn_attributes = (
                        loss_kl_dyn_attributes
                        + discounted_gaussian_attribute(
                            model_output["mu_scale"],
                            model_output["logvar_scale"],
                            model_output["mu_scale_dyn"],
                            model_output["logvar_scale_dyn"],
                            has_slots=True,
                        )
                    )
                if self.use_depth:
                    loss_kl_dyn_attributes = (
                        loss_kl_dyn_attributes
                        + discounted_gaussian_attribute(
                            model_output["mu_depth"],
                            model_output["logvar_depth"],
                            model_output["mu_depth_dyn"],
                            model_output["logvar_depth_dyn"],
                            has_slots=True,
                        )
                    )
                if self.use_transparency:
                    post_a = model_output["obj_on_a"].view(
                        batch_size,
                        sequence_length,
                        self.n_kp_enc,
                    )[:, num_static:]
                    post_b = model_output["obj_on_b"].view(
                        batch_size,
                        sequence_length,
                        self.n_kp_enc,
                    )[:, num_static:]
                    prior_a = model_output["obj_on_a_dyn"][
                        :, num_static - 1 :
                    ]
                    prior_b = model_output["obj_on_b_dyn"][
                        :, num_static - 1 :
                    ]
                    presence_kl = calc_kl_beta_dist(
                        post_a,
                        post_b,
                        prior_a,
                        prior_b,
                    ).sum(dim=-1)
                    presence_kl = (
                        presence_kl * discount.unsqueeze(0)
                    ).sum(dim=1).div(
                        discount.sum().clamp_min(1e-8)
                    ).mean()
                    loss_kl_dyn_attributes = (
                        loss_kl_dyn_attributes + presence_kl
                    )
        loss_kl_dyn_position = loss_kl_dyn
        loss_kl_dyn = loss_kl_dyn_position + loss_kl_dyn_attributes

        loss_proposal = self._calc_proposal_aux_loss(
            model_output.get("proposal_aux", None), x.device
        )
        # Dynamic-attribute Cell B uses the same partition-specific units as
        # Cell A: the constant-prior KL is an average over burn-in frames.
        # Static-broadcast Cell G intentionally retains its all-frame static
        # KL because no dynamic attribute prior is trained there.
        static_frame_count = (
            num_static
            if self.attribute_dyn_module is not None
            else sequence_length
        )
        static_model_output = {
            key: (
                value.view(
                    batch_size,
                    sequence_length,
                    *value.shape[1:],
                )[:, :static_frame_count].reshape(
                    batch_size * static_frame_count,
                    *value.shape[1:],
                )
                if torch.is_tensor(value)
                and value.ndim > 0
                and value.shape[0] == batch_size * sequence_length
                else value
            )
            for key, value in model_output.items()
        }
        static_losses = self.calc_elbo_static(
            x[:, :static_frame_count].contiguous(),
            static_model_output,
            warmup=warmup,
            beta_kl=beta_kl,
            beta_rec=0.0,
            kl_balance=kl_balance,
            recon_loss_type=recon_loss_type,
            recon_loss_func=recon_loss_func,
            noisy=noisy,
        )
        loss_kl_static = static_losses["kl"]
        diagnostics = model_output.get("dynamics_diagnostics", {})
        bound_violation = diagnostics.get(
            "position_bound_violation", None
        )
        if bound_violation is None:
            loss_position_bound = torch.zeros(
                (), device=x.device, dtype=loss_kl_dyn.dtype
            )
        else:
            loss_position_bound = bound_violation.square().mean()
        loss = (
            float(beta_rec) * loss_rec
            + float(beta_kl) * loss_kl_static
            + float(beta_dyn) * loss_kl_dyn
            + self.position_bound_loss_weight * loss_position_bound
            + loss_proposal
        )
        with torch.no_grad():
            psnr = -10 * torch.log10(F.mse_loss(rec_x, x_flat))

        zero = torch.zeros((), device=x.device, dtype=loss.dtype)
        return {
            "loss": loss,
            "psnr": psnr.detach(),
            "kl": loss_kl_static,
            "kl_dyn": loss_kl_dyn,
            "kl_dyn_position": loss_kl_dyn_position,
            "kl_dyn_attributes": loss_kl_dyn_attributes,
            "loss_rec": loss_rec,
            "obj_on_l1": model_output["obj_on"].abs().sum(-1).mean(),
            "loss_kl_kp": static_losses["loss_kl_kp"],
            "loss_kl_feat": static_losses["loss_kl_feat"],
            "loss_kl_obj_on": static_losses["loss_kl_obj_on"],
            "loss_kl_scale": static_losses["loss_kl_scale"],
            "loss_kl_depth": static_losses["loss_kl_depth"],
            "loss_proposal": loss_proposal,
            "loss_position_bound": loss_position_bound,
        }

    def calc_elbo(self, x, model_output, warmup=False, beta_kl=0.05, beta_dyn=1.0, beta_rec=1.0,
                  kl_balance=0.001, dynamic_discount=None, recon_loss_type="mse", recon_loss_func=None, balance=0.5,
                  beta_dyn_rec=0.1, num_static=4, noisy=False):
        if self.uses_factorized_position_prior:
            return self.calc_elbo_v2_position(
                x,
                model_output,
                beta_dyn=beta_dyn,
                beta_rec=beta_rec,
                beta_dyn_rec=beta_dyn_rec,
                beta_kl=beta_kl,
                kl_balance=kl_balance,
                warmup=warmup,
                noisy=noisy,
                num_static=num_static,
                dynamic_discount=dynamic_discount,
                recon_loss_type=recon_loss_type,
                recon_loss_func=recon_loss_func,
            )
        # x: [batch_size, timestep_horizon, ch, h, w]
        # num_static: "burn-in frames" number of timesteps to consider as posterior for the kl with constant priors
        # define losses
        kl_loss_func = ChamferLossKL(use_reverse_kl=False)
        if recon_loss_type == "vgg":
            if recon_loss_func is None:
                recon_loss_func = VGGDistance(device=x.device)
                # recon_loss_func = LPIPS().to(x.device)
        else:
            recon_loss_func = calc_reconstruction_loss

        # unpack output
        mu_p = model_output['kp_p']
        # gmap = model_output['gmap']
        mu = model_output['mu']
        logvar = model_output['logvar']
        z = model_output['z']
        z_base = model_output['z_base']
        mu_offset = model_output['mu_offset']
        logvar_offset = model_output['logvar_offset']
        rec_x = model_output['rec']
        mu_features = model_output['mu_features']
        logvar_features = model_output['logvar_features']
        z_features = model_output['z_features']
        mu_bg = model_output['mu_bg']
        logvar_bg = model_output['logvar_bg']
        z_bg = model_output['z_bg']
        mu_scale = model_output['mu_scale']
        logvar_scale = model_output['logvar_scale']
        z_scale = model_output['z_scale']
        mu_depth = model_output['mu_depth']
        logvar_depth = model_output['logvar_depth']
        z_depth = model_output['z_depth']
        # object stuff
        dec_objects_original = model_output['dec_objects_original']
        cropped_objects_original = model_output['cropped_objects_original']
        obj_on = model_output['obj_on']  # [batch_size, n_kp]
        obj_on_a = model_output['obj_on_a']  # [batch_size, n_kp]
        obj_on_b = model_output['obj_on_b']  # [batch_size, n_kp]
        alpha_masks = model_output['alpha_masks']  # [batch_size, n_kp, 1, h, w]

        # dynamics stuff
        mu_dyn = model_output['mu_dyn']
        logvar_dyn = model_output['logvar_dyn']
        mu_features_dyn = model_output['mu_features_dyn']
        logvar_features_dyn = model_output['logvar_features_dyn']
        obj_on_a_dyn = model_output['obj_on_a_dyn']
        obj_on_b_dyn = model_output['obj_on_b_dyn']
        mu_depth_dyn = model_output['mu_depth_dyn']
        logvar_depth_dyn = model_output['logvar_depth_dyn']
        mu_scale_dyn = model_output['mu_scale_dyn']
        logvar_scale_dyn = model_output['logvar_scale_dyn']
        mu_bg_features_dyn = model_output['mu_bg_dyn']
        logvar_bg_features_dyn = model_output['logvar_bg_dyn']

        batch_size = x.shape[0]
        timestep_horizon = self.timestep_horizon
        x = x.view(-1, *x.shape[2:])
        static_scale = 1
        dyn_scale = 1
        # discount for future steps
        future_steps = timestep_horizon - num_static + 1
        if dynamic_discount is None:
            discount = torch.ones(
                size=(future_steps,), device=x.device, dtype=rec_x.dtype
            )
        else:
            discount = dynamic_discount[:future_steps].to(
                device=x.device, dtype=rec_x.dtype
            )
            if discount.numel() != future_steps:
                raise ValueError(
                    f"Expected {future_steps} dynamics discounts, "
                    f"got {discount.numel()}"
                )
        discount_normalizer = discount.sum().clamp_min(1e-8)

        # --- reconstruction error --- #
        if dec_objects_original is not None and warmup:
            if recon_loss_type == "vgg":
                _, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                cropped_objects_original = cropped_objects_original.reshape(-1,
                                                                            *cropped_objects_original.shape[2:])
                if cropped_objects_original.shape[-1] < 32:
                    cropped_objects_original = F.interpolate(cropped_objects_original, size=32, mode='bilinear',
                                                             align_corners=False)
                    dec_objects_rgb = F.interpolate(dec_objects_rgb, size=32, mode='bilinear',
                                                    align_corners=False)
                loss_rec_obj = recon_loss_func(cropped_objects_original, dec_objects_rgb, reduction="none")

            else:
                _, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                # [batch_size * timestep_horizon, n_kp_enc, 3, patch_size, patch_size]
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                # [batch_size * timestep_horizon * n_kp_enc, 3, patch_size, patch_size]
                cropped_objects_original = cropped_objects_original.clone().reshape(-1,
                                                                                    *cropped_objects_original.shape[
                                                                                     2:])
                loss_rec_obj = calc_reconstruction_loss(cropped_objects_original, dec_objects_rgb,
                                                        loss_type='mse', reduction='none')
            loss_rec = loss_rec_obj + (0 * rec_x).mean()  # + (0 * rec_x).mean() for distributed training
            loss_rec = loss_rec.view(batch_size, timestep_horizon + 1, -1)
            # [batch_size, timestep_horizon + 1, n_kp_enc]
            loss_rec_0, loss_rec_future = loss_rec.split([num_static, timestep_horizon - num_static + 1], dim=1)
            loss_rec_future = beta_dyn_rec * discount[None, :, None] * loss_rec_future
            loss_rec = loss_rec_0.sum(dim=(-2, -1)).mean() + loss_rec_future.sum(dim=(-2, -1)).mean()
            # loss_rec = static_scale * loss_rec_0.sum(dim=(-2, -1)).mean() + dyn_scale * loss_rec_future.sum(dim=(-2, -1)).mean()
            psnr = torch.tensor(0.0, dtype=torch.float, device=x.device)
        else:
            if recon_loss_type == "vgg":
                loss_rec = recon_loss_func(x, rec_x, reduction="none")
            else:
                loss_rec = calc_reconstruction_loss(x, rec_x, loss_type='mse', reduction='none')

            loss_rec = loss_rec.view(batch_size, timestep_horizon + 1, -1)
            # consider discount
            loss_rec_0, loss_rec_future = loss_rec.split([num_static, timestep_horizon - num_static + 1], dim=1)
            loss_rec_future = beta_dyn_rec * discount[None, :, None] * loss_rec_future
            loss_rec = loss_rec_0.sum(dim=(-2, -1)).mean() + loss_rec_future.sum(dim=(-2, -1)).mean()
            # loss_rec = static_scale * loss_rec_0.sum(dim=(-2, -1)).mean() + dyn_scale * loss_rec_future.sum(dim=(-2, -1)).mean()

            with torch.no_grad():
                psnr = -10 * torch.log10(F.mse_loss(rec_x, x))
        # Match the factorized objective's per-frame reconstruction mean.
        loss_rec = loss_rec / float(timestep_horizon + 1)
        # --- end reconstruction error --- #

        # --- isolate the first timestep for kl with constant priors --- #
        # let num_static = t, timestep_horizon = T
        mu_0 = mu.reshape(batch_size, timestep_horizon + 1, *mu.shape[1:])[:, :num_static]  # [bs, t n_kp, 2]
        logvar_0 = logvar.reshape(batch_size, timestep_horizon + 1, *logvar.shape[1:])[:,
                   :num_static]  # [bs, t, n_kp, 2]
        mu_p_0 = mu_p.reshape(batch_size, timestep_horizon + 1, *mu_p.shape[1:])[:,
                 :num_static]  # [bs, t, n_kp_prior, 2]
        mu_offset_0 = mu_offset.reshape(batch_size, timestep_horizon + 1, *mu_offset.shape[1:])[:,
                      :num_static]  # [bs, t, n_kp, 2]
        logvar_offset_0 = logvar_offset.reshape(batch_size, timestep_horizon + 1, *logvar_offset.shape[1:])[:,
                          :num_static]
        mu_depth_0 = mu_depth.reshape(batch_size, timestep_horizon + 1, *mu_depth.shape[1:])[:,
                     :num_static]  # [bs, n_kp, 1]
        logvar_depth_0 = logvar_depth.reshape(batch_size, timestep_horizon + 1, *logvar_depth.shape[1:])[:, :num_static]
        mu_scale_0 = mu_scale.reshape(batch_size, timestep_horizon + 1, *mu_scale.shape[1:])[:,
                     :num_static]  # [bs, t, n_kp, 2]
        logvar_scale_0 = logvar_scale.reshape(batch_size, timestep_horizon + 1, *logvar_scale.shape[1:])[:, :num_static]
        obj_on_a_0 = obj_on_a.reshape(batch_size, timestep_horizon + 1, *obj_on_a.shape[1:])[:,
                     :num_static]  # [bs, t, n_kp]
        obj_on_b_0 = obj_on_b.reshape(batch_size, timestep_horizon + 1, *obj_on_b.shape[1:])[:,
                     :num_static]  # [bs, t, n_kp]
        mu_features_0 = mu_features.reshape(batch_size, timestep_horizon + 1, *mu_features.shape[1:])[:, :num_static]
        logvar_features_0 = logvar_features.reshape(batch_size, timestep_horizon + 1, *logvar_features.shape[1:])[:,
                            :num_static]
        # mu/logvar_features_0: [bs, n_kp, feat_dim]
        mu_bg_0 = mu_bg.reshape(batch_size, timestep_horizon + 1, *mu_bg.shape[1:])[:, :num_static]  # [bs, t, feat_dim]
        logvar_bg_0 = logvar_bg.reshape(batch_size, timestep_horizon + 1, *logvar_bg.shape[1:])[:, :num_static]
        # note: bg latent dim = a single particle's latent dim

        # --- end isolate the first timestep for kl with constant priors --- #

        # --- define priors --- #
        warmup_logvar = torch.log(torch.tensor(0.1 ** 2))
        logvar_kp = self.logvar_kp.expand_as(mu_p_0)
        logvar_offset_p = warmup_logvar if (warmup or noisy) else self.logvar_offset_p
        logvar_scale_p = warmup_logvar if (warmup or noisy) else self.logvar_scale_p
        # encourage objects to be 'on' during warmup
        obj_on_a_prior = torch.tensor(0.2, device=obj_on_a.device) if (warmup or noisy) else self.obj_on_a_p
        obj_on_b_prior = torch.tensor(0.1, device=obj_on_b.device) if (warmup or noisy) else self.obj_on_b_p
        mu_scale_prior = self.mu_scale_prior
        mu_tot = z_base.detach() + mu_offset  # TODO: detach z_base necessary?
        logvar_tot = logvar_offset
        # --- end priors --- #

        # --- kl-divergence for t <= tau --- #
        # kl-divergence and priors
        mu_prior = mu_p_0.reshape(-1, *mu_p_0.shape[2:])  # [bs * t, n_kp_prior, 2]
        logvar_prior = logvar_kp.reshape(-1, *logvar_kp.shape[2:])  # [bs * t, n_kp_prior, 2]
        # for t < tau, we separate for base and offset
        mu_post = mu_0.reshape(-1, *mu_0.shape[2:])  # [bs * t, n_kp, 2]
        # deterministic chamfer (separable chamfer-kl)
        logvar_post = torch.zeros_like(mu_post)
        # note: mu_p_0 is a duplication of the prior keypoints for the first timestep
        loss_kl_kp_base = kl_loss_func(mu_preds=mu_post, logvar_preds=logvar_post, mu_gts=mu_prior,
                                       logvar_gts=logvar_prior)  # [batch_size, ]
        loss_kl_kp_base = (
            loss_kl_kp_base.view(-1, num_static).sum(-1).mean()
            / float(num_static)
        )

        loss_kl_kp_offset = calc_kl(logvar_offset_0.reshape(-1, logvar_offset_0.shape[-1]),
                                    mu_offset_0.reshape(-1, mu_offset_0.shape[-1]), logvar_o=logvar_offset_p,
                                    reduce='none')
        loss_kl_kp_offset = (
            loss_kl_kp_offset.view(-1, num_static, self.n_kp_enc)
            .sum(dim=(-2, -1))
            .mean()
            / float(num_static)
        )
        # loss_kl_kp = loss_kl_kp_base + loss_kl_kp_offset
        loss_kl_kp = 0.5 * kl_balance * loss_kl_kp_base + loss_kl_kp_offset
        # loss_kl_kp = loss_kl_kp_base + kl_balance * loss_kl_kp_offset

        # depth
        loss_kl_depth = calc_kl(logvar_depth_0.reshape(-1, logvar_depth_0.shape[-1]),
                                mu_depth_0.reshape(-1, mu_depth_0.shape[-1]), reduce='none')
        loss_kl_depth = (
            loss_kl_depth.view(-1, num_static, self.n_kp_enc)
            .sum(dim=(-2, -1))
            .mean()
            / float(num_static)
        )
        if not self.use_depth:
            loss_kl_depth = torch.zeros((), device=x.device)

        # scale
        # assume sigmoid activation on z_scale
        loss_kl_scale = calc_kl(logvar_scale_0.reshape(-1, logvar_scale_0.shape[-1]),
                                mu_scale_0.reshape(-1, mu_scale_0.shape[-1]),
                                mu_o=mu_scale_prior, logvar_o=logvar_scale_p,
                                reduce='none')
        loss_kl_scale = (
            loss_kl_scale.view(-1, num_static, self.n_kp_enc)
            .sum(dim=(-2, -1))
            .mean()
            / float(num_static)
        )
        if not self.use_scale:
            loss_kl_scale = torch.zeros((), device=x.device)

        # obj_on (transparency)
        loss_kl_obj_on = calc_kl_beta_dist(obj_on_a_0, obj_on_b_0,
                                           obj_on_a_prior,
                                           obj_on_b_prior).sum(dim=(-2, -1))
        loss_kl_obj_on = loss_kl_obj_on.mean() / float(num_static)
        obj_on_l1 = torch.abs(obj_on).sum(-1).mean()  # just to get an idea how many particles are turned on
        if not self.use_transparency:
            loss_kl_obj_on = torch.zeros((), device=x.device)

        # features
        loss_kl_feat = calc_kl(logvar_features_0.reshape(-1, logvar_features_0.shape[-1]),
                               mu_features_0.reshape(-1, mu_features_0.shape[-1]), reduce='none')
        loss_kl_feat_obj = loss_kl_feat.view(-1, num_static, self.n_kp_enc)
        loss_kl_feat_obj = (
            loss_kl_feat_obj.sum(dim=(-2, -1)).mean()
            / float(num_static)
        )

        loss_kl_feat_bg = calc_kl(logvar_bg_0, mu_bg_0, reduce='none')
        loss_kl_feat_bg = loss_kl_feat_bg.mean()
        loss_kl_feat = loss_kl_feat_obj + loss_kl_feat_bg

        # --- end kl-divergence for t < tau --- #

        # --- kl-divergence for t >= tau --- #
        # dynamics
        # transparency
        obj_on_a_post = obj_on_a.reshape(batch_size, timestep_horizon + 1, *obj_on_a.shape[1:])[:, num_static:]
        obj_on_b_post = obj_on_b.reshape(batch_size, timestep_horizon + 1, *obj_on_b.shape[1:])[:, num_static:]

        obj_on_a_post = obj_on_a_post.reshape(-1, *obj_on_a_post.shape[2:])
        obj_on_b_post = obj_on_b_post.reshape(-1, *obj_on_b_post.shape[2:])
        obj_on_a_dyn = obj_on_a_dyn[:, num_static - 1:].reshape(-1, *obj_on_a_dyn.shape[2:])
        obj_on_b_dyn = obj_on_b_dyn[:, num_static - 1:].reshape(-1, *obj_on_b_dyn.shape[2:])

        loss_kl_obj_on_dyn = calc_kl_beta_dist(obj_on_a_post, obj_on_b_post,
                                               obj_on_a_dyn, obj_on_b_dyn, balance=balance).sum(-1)
        loss_kl_obj_on_dyn = loss_kl_obj_on_dyn.reshape(batch_size, -1)
        loss_kl_obj_on_dyn = (loss_kl_obj_on_dyn * discount[None, :]).sum(-1).mean()
        if not self.use_transparency:
            loss_kl_obj_on_dyn = torch.zeros((), device=x.device)

        # position
        mu_dyn_post_offset = mu_tot.reshape(batch_size, timestep_horizon + 1, *mu_tot.shape[1:])[:, num_static:]
        logvar_dyn_post_offset = logvar_tot.reshape(batch_size, timestep_horizon + 1, *logvar_tot.shape[1:])[:,
                                 num_static:]
        loss_kl_kp_dyn_offset = calc_kl(logvar_dyn_post_offset.reshape(-1, logvar_dyn_post_offset.shape[-1]),
                                        mu_dyn_post_offset.reshape(-1, mu_dyn_post_offset.shape[-1]),
                                        mu_o=mu_dyn[:, num_static - 1:].reshape(-1, mu_dyn.shape[-1]),
                                        logvar_o=logvar_dyn[:, num_static - 1:].reshape(-1, logvar_dyn.shape[-1]),
                                        reduce='none',
                                        balance=balance)
        loss_kl_kp_dyn = loss_kl_kp_dyn_offset
        loss_kl_kp_dyn = (loss_kl_kp_dyn.view(batch_size, -1, self.n_kp_enc)).sum(-1)
        loss_kl_kp_dyn = (loss_kl_kp_dyn * discount[None, :]).sum(-1).mean()

        # scale
        mu_scale_dyn_post = mu_scale.reshape(batch_size, timestep_horizon + 1, *mu_scale.shape[1:])[:, num_static:]
        logvar_scale_dyn_post = logvar_scale.reshape(batch_size, timestep_horizon + 1, *logvar_scale.shape[1:])[:,
                                num_static:]
        loss_kl_scale_dyn = calc_kl(logvar_scale_dyn_post.reshape(-1, logvar_scale_dyn_post.shape[-1]),
                                    mu_scale_dyn_post.reshape(-1, mu_scale_dyn_post.shape[-1]),
                                    mu_o=mu_scale_dyn[:, num_static - 1:].reshape(-1, mu_scale_dyn.shape[-1]),
                                    logvar_o=logvar_scale_dyn[:, num_static - 1:].reshape(-1,
                                                                                          logvar_scale_dyn.shape[-1]),
                                    reduce='none', balance=balance)
        loss_kl_scale_dyn = (loss_kl_scale_dyn.view(batch_size, -1, self.n_kp_enc)).sum(-1)
        loss_kl_scale_dyn = (loss_kl_scale_dyn * discount[None, :]).sum(-1).mean()
        if not self.use_scale:
            loss_kl_scale_dyn = torch.zeros((), device=x.device)

        # depth
        mu_depth_dyn_post = mu_depth.reshape(batch_size, timestep_horizon + 1, *mu_depth.shape[1:])[:, num_static:]
        logvar_depth_dyn_post = logvar_depth.reshape(batch_size, timestep_horizon + 1, *logvar_depth.shape[1:])[:,
                                num_static:]
        loss_kl_depth_dyn = calc_kl(logvar_depth_dyn_post.reshape(-1, logvar_depth_dyn_post.shape[-1]),
                                    mu_depth_dyn_post.reshape(-1, mu_depth_dyn_post.shape[-1]),
                                    mu_o=mu_depth_dyn[:, num_static - 1:].reshape(-1, mu_depth_dyn.shape[-1]),
                                    logvar_o=logvar_depth_dyn[:, num_static - 1:].reshape(-1,
                                                                                          logvar_depth_dyn.shape[-1]),
                                    reduce='none', balance=balance)
        loss_kl_depth_dyn = (loss_kl_depth_dyn.view(batch_size, -1, self.n_kp_enc)).sum(-1)
        loss_kl_depth_dyn = (loss_kl_depth_dyn * discount[None, :]).sum(-1).mean()
        if not self.use_depth:
            loss_kl_depth_dyn = torch.zeros((), device=x.device)

        # features
        mu_features_dyn_post = mu_features.reshape(batch_size, timestep_horizon + 1, *mu_features.shape[1:])[:,
                               num_static:]
        logvar_features_dyn_post = logvar_features.reshape(batch_size, timestep_horizon + 1,
                                                           *logvar_features.shape[1:])[:, num_static:]
        loss_kl_features_dyn = calc_kl(logvar_features_dyn_post.reshape(-1, logvar_features_dyn_post.shape[-1]),
                                       mu_features_dyn_post.reshape(-1, mu_features_dyn_post.shape[-1]),
                                       mu_o=mu_features_dyn[:, num_static - 1:].reshape(-1, mu_features_dyn.shape[-1]),
                                       logvar_o=logvar_features_dyn[:, num_static - 1:].reshape(-1,
                                                                                                logvar_features_dyn.shape[
                                                                                                    -1]),
                                       reduce='none', balance=balance)
        loss_kl_features_dyn = (
            loss_kl_features_dyn.view(batch_size, -1, self.n_kp_enc)).sum(-1)
        loss_kl_features_dyn = (loss_kl_features_dyn * discount[None, :]).sum(-1).mean()

        # bg featuers
        mu_bg_dyn_post = mu_bg.reshape(batch_size, timestep_horizon + 1, *mu_bg.shape[1:])[:, num_static:]
        logvar_bg_dyn_post = logvar_bg.reshape(batch_size, timestep_horizon + 1, *logvar_bg.shape[1:])[:, num_static:]
        loss_kl_bg_dyn = calc_kl(logvar_bg_dyn_post.reshape(-1, logvar_bg_dyn_post.shape[-1]),
                                 mu_bg_dyn_post.reshape(-1, mu_bg_dyn_post.shape[-1]),
                                 mu_o=mu_bg_features_dyn[:, num_static - 1:].reshape(-1, mu_bg_features_dyn.shape[-1]),
                                 logvar_o=logvar_bg_features_dyn[:, num_static - 1:].reshape(-1,
                                                                                             logvar_bg_features_dyn.shape[
                                                                                                 -1]),
                                 reduce='none', balance=balance)
        loss_kl_bg_dyn = loss_kl_bg_dyn.view(batch_size, -1)
        loss_kl_bg_dyn = (loss_kl_bg_dyn * discount[None, :]).sum(-1).mean()

        # total dynamics kl
        loss_kl_dyn = sum(
            [
                loss_kl_kp_dyn,
                loss_kl_obj_on_dyn,
                loss_kl_depth_dyn,
                loss_kl_scale_dyn,
                loss_kl_features_dyn,
                loss_kl_bg_dyn,
            ]
        ) / discount_normalizer

        # --- end kl-divergence for t >= tau --- #

        # total losses
        # loss_kl = loss_kl_kp + loss_kl_depth + loss_kl_scale + loss_kl_obj_on + kl_balance * loss_kl_feat
        loss_kl = loss_kl_kp + loss_kl_scale + loss_kl_obj_on + kl_balance * (loss_kl_feat + loss_kl_depth)
        # loss_kl = kl_balance * loss_kl_kp + loss_kl_depth + loss_kl_scale + loss_kl_obj_on + kl_balance * loss_kl_feat
        # loss_kl = kl_balance * (loss_kl_kp + loss_kl_depth + loss_kl_scale + loss_kl_obj_on + loss_kl_feat)
        loss_proposal = self._calc_proposal_aux_loss(model_output.get('proposal_aux', None), x.device)
        loss = (
            beta_rec * loss_rec
            + beta_kl * static_scale * loss_kl
            + beta_dyn * dyn_scale * loss_kl_dyn
            + loss_proposal
        )
        if recon_loss_type == "vgg":
            loss = 1e-3 * loss
            # scale-by-pixel
            # loss_scale = 1 / (x.shape[1] * x.shape[2] * x.shape[3])
            # loss = 1e-7 * loss
        loss_dict = {'loss': loss, 'psnr': psnr.detach(), 'kl': loss_kl, 'kl_dyn': loss_kl_dyn, 'loss_rec': loss_rec,
                     'obj_on_l1': obj_on_l1, 'loss_kl_kp': loss_kl_kp, 'loss_kl_feat': loss_kl_feat,
                     'loss_kl_obj_on': loss_kl_obj_on, 'loss_kl_scale': loss_kl_scale,
                     'loss_kl_depth': loss_kl_depth, 'loss_proposal': loss_proposal}
        return loss_dict

    def calc_elbo_static(self, x, model_output, warmup=False, beta_kl=0.05, beta_dyn=1.0, beta_rec=1.0,
                         kl_balance=0.001, dynamic_discount=None, recon_loss_type="mse", recon_loss_func=None,
                         balance=0.5, noisy=False):
        # x: [batch_size, timestep_horizon, ch, h, w]
        # constant prior for all timesteps (single image DLP)
        # balance: kl balance for dynamics kl posterior and prior
        # define losses
        kl_loss_func = ChamferLossKL(use_reverse_kl=False)
        if recon_loss_type == "vgg":
            if recon_loss_func is None:
                recon_loss_func = VGGDistance(device=x.device)
                # recon_loss_func = LPIPS().to(x.device)
        else:
            recon_loss_func = calc_reconstruction_loss

        # unpack output
        mu_p = model_output['kp_p']
        # gmap = model_output['gmap']
        mu = model_output['mu']
        logvar = model_output['logvar']
        z = model_output['z']
        z_base = model_output['z_base']
        mu_offset = model_output['mu_offset']
        logvar_offset = model_output['logvar_offset']
        rec_x = model_output['rec']
        mu_features = model_output['mu_features']
        logvar_features = model_output['logvar_features']
        z_features = model_output['z_features']
        mu_bg = model_output['mu_bg']
        logvar_bg = model_output['logvar_bg']
        z_bg = model_output['z_bg']
        mu_scale = model_output['mu_scale']
        logvar_scale = model_output['logvar_scale']
        z_scale = model_output['z_scale']
        mu_depth = model_output['mu_depth']
        logvar_depth = model_output['logvar_depth']
        z_depth = model_output['z_depth']
        # object stuff
        dec_objects_original = model_output['dec_objects_original']
        cropped_objects_original = model_output['cropped_objects_original']
        obj_on = model_output['obj_on']  # [batch_size, n_kp]
        obj_on_a = model_output['obj_on_a']  # [batch_size, n_kp]
        obj_on_b = model_output['obj_on_b']  # [batch_size, n_kp]
        alpha_masks = model_output['alpha_masks']  # [batch_size, n_kp, 1, h, w]

        batch_size = x.shape[0]
        timestep_horizon = x.shape[1] - 1
        x = x.view(-1, *x.shape[2:])

        # --- reconstruction error --- #
        if dec_objects_original is not None and warmup:
            if recon_loss_type == "vgg":
                _, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                cropped_objects_original = cropped_objects_original.reshape(-1,
                                                                            *cropped_objects_original.shape[2:])
                if cropped_objects_original.shape[-1] < 32:
                    cropped_objects_original = F.interpolate(cropped_objects_original, size=32, mode='bilinear',
                                                             align_corners=False)
                    dec_objects_rgb = F.interpolate(dec_objects_rgb, size=32, mode='bilinear',
                                                    align_corners=False)
                loss_rec_obj = recon_loss_func(cropped_objects_original, dec_objects_rgb, reduction="mean")

            else:
                _, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                cropped_objects_original = cropped_objects_original.clone().reshape(-1,
                                                                                    *cropped_objects_original.shape[
                                                                                     2:])
                loss_rec_obj = calc_reconstruction_loss(cropped_objects_original, dec_objects_rgb,
                                                        loss_type='mse', reduction='mean')
            loss_rec = loss_rec_obj + (0 * rec_x).mean()  # + (0 * rec_x).mean() for distributed training
            psnr = torch.tensor(0.0, dtype=torch.float, device=x.device)
        else:
            if recon_loss_type == "vgg":
                loss_rec = recon_loss_func(x, rec_x, reduction="none")
            else:
                loss_rec = calc_reconstruction_loss(x, rec_x, loss_type='mse', reduction='none')

            with torch.no_grad():
                psnr = -10 * torch.log10(F.mse_loss(rec_x, x))
                # batch_psnrs.append(psnr.data.cpu().item())
            loss_rec = loss_rec.view(batch_size, timestep_horizon + 1, -1)
            loss_rec = loss_rec.sum(-1).mean()

        # --- end reconstruction error --- #

        # --- define priors --- #
        warmup_logvar = torch.log(torch.tensor(0.1 ** 2))
        logvar_kp = self.logvar_kp.expand_as(mu_p)
        logvar_offset_p = warmup_logvar if (warmup or noisy) else self.logvar_offset_p
        logvar_scale_p = warmup_logvar if (warmup or noisy) else self.logvar_scale_p
        # encourage objects to be 'on' during warmup
        obj_on_a_prior = torch.tensor(0.2, device=obj_on_a.device) if (warmup or noisy) else self.obj_on_a_p
        obj_on_b_prior = torch.tensor(0.1, device=obj_on_b.device) if (warmup or noisy) else self.obj_on_b_p
        mu_scale_prior = self.mu_scale_prior
        # --- end priors --- #

        # --- kl-divergence for t = 0 --- #
        # kl-divergence and priors
        mu_prior = mu_p
        logvar_prior = logvar_kp
        mu_post = mu
        logvar_post = torch.zeros_like(mu)
        loss_kl_kp_base = kl_loss_func(mu_preds=mu_post, logvar_preds=logvar_post, mu_gts=mu_prior,
                                       logvar_gts=logvar_prior)  # [batch_size, ]
        loss_kl_kp_base = loss_kl_kp_base.mean()

        loss_kl_kp_offset = calc_kl(logvar_offset.reshape(-1, logvar_offset.shape[-1]),
                                    mu_offset.reshape(-1, mu_offset.shape[-1]), logvar_o=logvar_offset_p,
                                    reduce='none')
        loss_kl_kp_offset = (loss_kl_kp_offset.view(-1, self.n_kp_enc)).sum(-1).mean()
        loss_kl_kp = 0.5 * kl_balance * loss_kl_kp_base + loss_kl_kp_offset

        # depth
        loss_kl_depth = calc_kl(logvar_depth.reshape(-1, logvar_depth.shape[-1]),
                                mu_depth.reshape(-1, mu_depth.shape[-1]), reduce='none')
        loss_kl_depth = (loss_kl_depth.view(-1, self.n_kp_enc)).sum(-1).mean()
        if not self.use_depth:
            loss_kl_depth = torch.zeros((), device=x.device)

        # scale
        # assume sigmoid activation on z_scale
        loss_kl_scale = calc_kl(logvar_scale.reshape(-1, logvar_scale.shape[-1]),
                                mu_scale.reshape(-1, mu_scale.shape[-1]),
                                mu_o=mu_scale_prior, logvar_o=logvar_scale_p,
                                reduce='none')
        loss_kl_scale = (loss_kl_scale.view(-1, self.n_kp_enc)).sum(-1).mean()
        if not self.use_scale:
            loss_kl_scale = torch.zeros((), device=x.device)

        # obj_on
        loss_kl_obj_on = calc_kl_beta_dist(obj_on_a, obj_on_b,
                                           obj_on_a_prior,
                                           obj_on_b_prior).sum(-1)
        loss_kl_obj_on = loss_kl_obj_on.mean()
        obj_on_l1 = torch.abs(obj_on).sum(-1).mean()  # just to get an idea how many particles are turned on
        if not self.use_transparency:
            loss_kl_obj_on = torch.zeros((), device=x.device)

        # features
        loss_kl_feat = calc_kl(logvar_features.reshape(-1, logvar_features.shape[-1]),
                               mu_features.reshape(-1, mu_features.shape[-1]), reduce='none')
        loss_kl_feat_obj = loss_kl_feat.view(-1, self.n_kp_enc)
        loss_kl_feat_obj = loss_kl_feat_obj.sum(-1).mean()

        loss_kl_feat_bg = calc_kl(logvar_bg, mu_bg, reduce='none')
        loss_kl_feat_bg = loss_kl_feat_bg.mean()
        loss_kl_feat = loss_kl_feat_obj + loss_kl_feat_bg

        # total losses
        # loss_kl = loss_kl_kp + loss_kl_depth + loss_kl_scale + loss_kl_obj_on + kl_balance * loss_kl_feat
        loss_kl = loss_kl_kp + loss_kl_scale + loss_kl_obj_on + kl_balance * (loss_kl_feat + loss_kl_depth)
        loss_proposal = self._calc_proposal_aux_loss(model_output.get('proposal_aux', None), x.device)
        loss = beta_rec * loss_rec + beta_kl * loss_kl + loss_proposal
        if recon_loss_type == "vgg":
            loss = 1e-3 * loss
        loss_kl_dyn = torch.tensor(0.0, device=x.device)
        loss_dict = {'loss': loss, 'psnr': psnr.detach(), 'kl': loss_kl, 'kl_dyn': loss_kl_dyn, 'loss_rec': loss_rec,
                     'obj_on_l1': obj_on_l1, 'loss_kl_kp': loss_kl_kp, 'loss_kl_feat': loss_kl_feat,
                     'loss_kl_obj_on': loss_kl_obj_on, 'loss_kl_scale': loss_kl_scale,
                     'loss_kl_depth': loss_kl_depth, 'loss_proposal': loss_proposal}
        return loss_dict

    def lerp(self, other, betta):
        # weight interpolation for ema - not used in the paper
        if hasattr(other, 'module'):
            other = other.module
        with torch.no_grad():
            params = self.parameters()
            other_param = other.parameters()
            for p, p_other in zip(params, other_param):
                p.data.lerp_(p_other.data, 1.0 - betta)
