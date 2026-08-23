"""
Single-GPU training of DDLP
"""
# imports
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib
import argparse
from pathlib import Path
import random
# torch
import torch
import torch.nn.functional as F
from utils.loss_functions import calc_reconstruction_loss, VGGDistance
from utils.latent_overshooting import (
    calc_position_latent_overshooting_kl,
    latent_overshooting_weight_for_epoch,
    parse_latent_overshooting_horizons,
)
from utils.interleaved_shooting import (
    interleaved_forward_and_loss,
    validate_interleaved_config,
)
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import torch.optim as optim
# modules
from models import ObjectDynamicsDLP
# datasets
from datasets.get_dataset import get_video_dataset
# util functions
from utils.util_func import plot_keypoints_on_image_batch, prepare_logdir, save_config, log_line, \
    plot_bb_on_image_batch_from_z_scale_nms, plot_bb_on_image_batch_from_masks_nms, get_config
from eval.eval_model import evaluate_validation_elbo_dyn, animate_trajectory_ddlp
from eval.eval_gen_metrics import eval_ddlp_im_metric
from utils.model_config import (
    proposal_context_indices_for_epoch,
    proposal_context_log_message,
)

matplotlib.use("Agg")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def offset_scale_for_epoch(epoch, disabled_epochs=0, ramp_epochs=0):
    disabled_epochs = max(0, int(disabled_epochs))
    ramp_epochs = max(0, int(ramp_epochs))
    if epoch < disabled_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, (epoch - disabled_epochs + 1) / ramp_epochs))


def dynamics_beta_for_epoch(epoch, beta_max, start_epoch=0, ramp_epochs=0):
    if epoch < int(start_epoch):
        return 0.0
    ramp_epochs = max(0, int(ramp_epochs))
    if ramp_epochs == 0:
        return float(beta_max)
    progress = (float(epoch) - float(start_epoch)) / float(ramp_epochs)
    return float(beta_max) * min(max(progress, 0.0), 1.0)


def parse_optional_epoch(value, *, key):
    if value is None:
        return None
    value = int(value)
    if value < 0:
        raise ValueError(f"{key} must be non-negative or null")
    return value


def _filter_checkpoint_state_dict_for_weights_only(
    state_dict,
    model,
    *,
    ignore_shape_mismatch=False,
    exclude_prefixes=(),
):
    """Prepare a checkpoint state dict for architecture-changing warm starts.

    ``checkpoint_load_mode='weights_only'`` is used both for ordinary
    optimizer-reset resumes and for more surgical warm starts, for example
    deterministic AE -> full VAE with a newly constructed dynamics module.
    This helper keeps the historical behavior by default, while optionally
    dropping tensors whose shapes no longer match the target model.
    """
    skipped_shape_mismatch = []
    skipped_missing_target = []
    if getattr(model, "uses_factorized_position_prior", False):
        state_dict = {
            key: value for key, value in state_dict.items()
            if not key.startswith('dyn_module.')
        }
    if exclude_prefixes:
        state_dict = {
            key: value for key, value in state_dict.items()
            if not key.startswith(tuple(exclude_prefixes))
        }
    if ignore_shape_mismatch:
        target_state = model.state_dict()
        filtered = {}
        for key, value in state_dict.items():
            if key not in target_state:
                skipped_missing_target.append(
                    {
                        "key": key,
                        "checkpoint_shape": tuple(value.shape),
                    }
                )
                continue
            if tuple(value.shape) == tuple(target_state[key].shape):
                filtered[key] = value
            else:
                skipped_shape_mismatch.append(
                    {
                        "key": key,
                        "checkpoint_shape": tuple(value.shape),
                        "model_shape": tuple(target_state[key].shape),
                    }
                )
        state_dict = filtered
    return state_dict, skipped_shape_mismatch, skipped_missing_target


def train_ddlp(
    config_path='./configs/balls.json',
    *,
    num_epochs_override=None,
):
    # load config
    try:
        config = get_config(config_path)
    except FileNotFoundError:
        raise SystemExit("config file not found")
    if num_epochs_override is not None:
        num_epochs_override = int(num_epochs_override)
        if num_epochs_override <= 0:
            raise ValueError("num_epochs_override must be positive")
        config['num_epochs'] = num_epochs_override
    shooting_config = validate_interleaved_config(config)
    probabilistic_regime = shooting_config["probabilistic_regime"]
    interleaved_training = probabilistic_regime == "interleaved"
    training_stage = shooting_config["training_stage"]
    train_steps_per_epoch = config.get("train_steps_per_epoch")
    if train_steps_per_epoch is not None:
        train_steps_per_epoch = int(train_steps_per_epoch)
        if train_steps_per_epoch <= 0:
            raise ValueError("train_steps_per_epoch must be positive")
    max_train_steps = config.get("max_train_steps")
    if max_train_steps is not None:
        max_train_steps = int(max_train_steps)
        if max_train_steps <= 0:
            raise ValueError("max_train_steps must be positive")
    hparams = config  # to save a copy of the hyper-parameters
    seed = int(config.get('seed', 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # data and general
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    root = config['root']  # dataset root
    animation_horizon = config['animation_horizon']
    train_animation_horizon = int(
        config.get('train_animation_horizon', animation_horizon)
    )
    validation_horizon = int(config.get('validation_horizon', animation_horizon))
    batch_size = config['batch_size']
    gradient_accumulation_steps = int(
        config.get('gradient_accumulation_steps', 1)
    )
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    effective_batch_size = int(
        config.get(
            'effective_batch_size',
            batch_size * gradient_accumulation_steps,
        )
    )
    if effective_batch_size != batch_size * gradient_accumulation_steps:
        raise ValueError(
            "effective_batch_size must equal batch_size * "
            "gradient_accumulation_steps"
        )
    lr = config['lr']
    num_epochs = config['num_epochs']
    topk = min(config['topk'], config['n_kp_enc'])  # top-k particles to plot
    eval_epoch_freq = config['eval_epoch_freq']
    weight_decay = config['weight_decay']
    iou_thresh = config['iou_thresh']  # threshold for NMS for plotting bounding boxes
    run_prefix = config['run_prefix']
    load_model = config['load_model']
    pretrained_path = config['pretrained_path']  # path of pretrained model to load, if None, train from scratch
    adam_betas = config['adam_betas']
    adam_eps = config['adam_eps']
    scheduler_gamma = config['scheduler_gamma']
    eval_im_metrics = config['eval_im_metrics']
    cond_steps = config['cond_steps']  # conditional frames for the dynamics module during inference
    validation_cond_steps = int(config.get('validation_cond_steps', cond_steps))
    device = os.environ.get('DDLP_DEVICE', config['device'])
    if 'cuda' in device:
        device = torch.device(f'{device}' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device('cpu')
    
    # model
    timestep_horizon = config['timestep_horizon']
    kp_range = config['kp_range']
    kp_activation = config['kp_activation']
    enc_channels = config['enc_channels']
    prior_channels = config['prior_channels']
    pad_mode = config['pad_mode']
    n_kp = config['n_kp']  # kp **per patch** in prior, best to leave at 1
    n_kp_prior = config['n_kp_prior']  # number of prior kp to filter for the kl
    n_kp_enc = config['n_kp_enc']  # total posterior kp
    patch_size = config['patch_size']  # prior patch size
    anchor_s = config['anchor_s']  # posterior patch/glimpse ratio of image size
    learned_feature_dim = config['learned_feature_dim']
    dropout = config['dropout']
    use_resblock = config['use_resblock']
    use_correlation_heatmaps = config['use_correlation_heatmaps']  # use heatmaps for tracking
    enable_enc_attn = config['enable_enc_attn']  # enable attention between patches in the particle encoder
    filtering_heuristic = config["filtering_heuristic"]  # filtering heuristic to filter prior keypoints
    use_depth = config.get('use_depth', True)
    use_transparency = config.get('use_transparency', True)
    use_scale = config.get('use_scale', True)
    fixed_scale_value = config.get('fixed_scale_value', anchor_s)
    scale_mode = config.get('scale_mode', 'framewise_debug')
    scale_decode_mode = config.get('scale_decode_mode', 'spatial_transform_only')
    scale_moment_factor = config.get('scale_moment_factor', None)
    scale_moment_eps = config.get('scale_moment_eps', 1e-6)
    scale_moment_detach = config.get('scale_moment_detach', True)
    scale_min = config.get('scale_min', None)
    scale_max = config.get('scale_max', None)
    use_recentering = config.get('use_recentering', False)
    recenter_update_position = bool(config.get('recenter_update_position', True))
    recenter_weight_mode = config.get('recenter_weight_mode', 'alpha')
    use_fg_derived_bg_mask = config.get('use_fg_derived_bg_mask', True)
    use_sequence_shared_bg = config.get('use_sequence_shared_bg', False)
    use_additive_composition = config.get('use_additive_composition', False)
    composition_mode = config.get('composition_mode', 'legacy_depth')
    content_mode = config.get('content_mode', 'framewise_debug')
    background_mode = config.get('background_mode', None)
    use_fixed_background = config.get('use_fixed_background', False)
    fixed_bg_value = float(config.get('fixed_bg_value', 1.0))
    learn_fixed_background = bool(config.get('learn_fixed_background', True))
    learn_fixed_RGB_background = bool(config.get('learn_fixed_RGB_background', False))
    sequence_encoder_mode = str(config.get('sequence_encoder_mode', 'legacy')).strip().lower()
    dynamics_mode = str(config.get('dynamics_mode', 'scheduled')).strip().lower()
    deterministic_model = bool(config.get('deterministic_model', False))
    dynamics_prior_type = config.get('dynamics_prior_type', 'legacy')
    position_prior_type = config.get('position_prior_type', None)
    dynamics_dt = float(config.get('dynamics_dt', 1.0))
    dynamics_relation_aggregation = config.get(
        'dynamics_relation_aggregation',
        config.get('relation_aggregation', 'gated_sum'),
    )
    dynamics_acceleration_bound_enabled = bool(
        config.get('dynamics_acceleration_bound_enabled', False)
    )
    dynamics_max_acceleration_px = float(
        config.get('dynamics_max_acceleration_px', 1.0)
    )
    dynamics_environment_enabled = bool(
        config.get('dynamics_environment_enabled', True)
    )
    dynamics_environment_grid_size = int(
        config.get('dynamics_environment_grid_size', 8)
    )
    dynamics_pair_bias_hidden_dim = int(
        config.get('dynamics_pair_bias_hidden_dim', 64)
    )
    dynamics_pair_bias_symmetric = bool(
        config.get('dynamics_pair_bias_symmetric', True)
    )
    dynamics_pair_bias_max_abs = float(
        config.get('dynamics_pair_bias_max_abs', 1.0)
    )
    dynamics_pair_bias_num_layers = int(
        config.get('dynamics_pair_bias_num_layers', 2)
    )
    dynamics_pair_bias_detach_static = bool(
        config.get('dynamics_pair_bias_detach_static', True)
    )
    dynamics_pair_bias_content_norm = config.get(
        'dynamics_pair_bias_content_norm',
        'layernorm',
    )
    velocity_smoother_type = config.get('velocity_smoother_type', 'none')
    velocity_smoother_mode = config.get(
        'velocity_smoother_mode',
        'residual',
    )
    velocity_smoother_d_model = int(
        config.get('velocity_smoother_d_model', 64)
    )
    velocity_smoother_d_state = int(
        config.get('velocity_smoother_d_state', 64)
    )
    velocity_smoother_n_layers = int(
        config.get('velocity_smoother_n_layers', 1)
    )
    velocity_smoother_dropout = float(
        config.get('velocity_smoother_dropout', 0.0)
    )
    velocity_smoother_residual_init = float(
        config.get('velocity_smoother_residual_init', 0.0)
    )
    velocity_smoother_fir_window = int(
        config.get('velocity_smoother_fir_window', 3)
    )
    collision_transition_mode = config.get(
        'collision_transition_mode',
        'velocity_increment',
    )
    collision_bounded_residual_use_eta = bool(
        config.get('collision_bounded_residual_use_eta', True)
    )
    collision_bounded_residual_eta_mode = config.get(
        'collision_bounded_residual_eta_mode',
        'learned_global',
    )
    collision_bounded_residual_eta_min_px = float(
        config.get('collision_bounded_residual_eta_min_px', 0.0)
    )
    collision_bounded_residual_eta_max_px = float(
        config.get('collision_bounded_residual_eta_max_px', 3.0)
    )
    collision_bounded_residual_eta_init_px = float(
        config.get('collision_bounded_residual_eta_init_px', 1.0)
    )
    collision_use_scale_features = bool(
        config.get('collision_use_scale_features', True)
    )
    collision_use_content_features = bool(
        config.get('collision_use_content_features', True)
    )
    collision_use_velocity_features = bool(
        config.get('collision_use_velocity_features', True)
    )
    position_bound_loss_weight = float(
        config.get('position_bound_loss_weight', 0.0)
    )
    attribute_prior_type = config.get(
        'attribute_prior_type', 'static_broadcast'
    )
    legacy_training_stage = str(
        config.get('training_stage', 'native_ddlp')
    ).strip().lower()
    if legacy_training_stage not in {'native_ddlp', 'stage1'}:
        raise ValueError(
            "train_ddlp.py implements Stage 1 DDLP training. "
            "Use train_prior_rollout.py for Stage 2."
        )
    dynamics_temporal_relative_bias = bool(
        config.get('dynamics_temporal_relative_bias', True)
    )
    dynamics_particle_index_bias = bool(
        config.get('dynamics_particle_index_bias', False)
    )
    dynamics_relation_dim = int(config.get('dynamics_relation_dim', 64))
    dynamics_max_delta = float(config.get('dynamics_max_delta', 1.0))
    posterior_position_mode = config.get('posterior_position_mode', 'legacy')
    posterior_logvar_parameterization = config.get(
        'posterior_logvar_parameterization', 'unbounded'
    )
    posterior_std_min_px = float(config.get('posterior_std_min_px', 0.1))
    posterior_std_init_px = float(config.get('posterior_std_init_px', 0.5))
    posterior_std_max_px = float(config.get('posterior_std_max_px', 4.0))
    tracking_position_source = config.get('tracking_position_source', 'sample')
    posterior_stochastic_start_epoch = config.get(
        'posterior_stochastic_start_epoch', None
    )
    if posterior_stochastic_start_epoch is not None:
        posterior_stochastic_start_epoch = int(
            posterior_stochastic_start_epoch
        )
    beta_dyn_ramp_epochs = int(config.get('beta_dyn_ramp_epochs', 0))
    checkpoint_load_mode = str(
        config.get('checkpoint_load_mode', 'resume')
    ).strip().lower()
    if checkpoint_load_mode not in {'resume', 'weights_only'}:
        raise ValueError(
            "checkpoint_load_mode must be 'resume' or 'weights_only', "
            f"got {checkpoint_load_mode!r}"
        )
    reset_posterior_logvar_on_load = bool(
        config.get('reset_posterior_logvar_on_load', False)
    )
    ignore_incompatible_checkpoint_shapes = bool(
        config.get('ignore_incompatible_checkpoint_shapes', False)
    )
    checkpoint_exclude_prefixes = config.get(
        'checkpoint_exclude_prefixes', []
    )
    if isinstance(checkpoint_exclude_prefixes, str):
        checkpoint_exclude_prefixes = [checkpoint_exclude_prefixes]
    checkpoint_exclude_prefixes = tuple(
        str(prefix) for prefix in checkpoint_exclude_prefixes
    )
    proposal_type = config.get('proposal_type', 'patch')
    proposal_selection_method = config.get('proposal_selection_method', None)
    prior_proposal_selection_method = config.get('prior_proposal_selection_method', None)
    n_proposal_candidates = config.get('n_proposal_candidates', None)
    proposal_nms_iou_thresh = config.get('proposal_nms_iou_thresh', 0.1)
    proposal_nms_box_size_px = config.get('proposal_nms_box_size_px', None)
    proposal_soft_tau = config.get('proposal_soft_tau', 0.1)
    proposal_soft_sinkhorn_iters = config.get('proposal_soft_sinkhorn_iters', 5)
    proposal_entmax_alpha = config.get('proposal_entmax_alpha', 1.5)
    proposal_entmax_tau = config.get('proposal_entmax_tau', 0.1)
    proposal_soft_nms_gamma = config.get('proposal_soft_nms_gamma', 4.0)
    proposal_soft_nms_sigma_px = config.get('proposal_soft_nms_sigma_px', 12.0)
    proposal_slot_attention_iters = config.get('proposal_slot_attention_iters', 3)
    proposal_slot_attention_dim = config.get('proposal_slot_attention_dim', 64)
    proposal_slot_attention_tau = config.get('proposal_slot_attention_tau', 1.0)
    proposal_slot_attention_use_position = config.get('proposal_slot_attention_use_position', True)
    proposal_slot_attention_use_variance = config.get('proposal_slot_attention_use_variance', True)
    proposal_slot_attention_use_score = config.get('proposal_slot_attention_use_score', True)
    proposal_heatmap_temperature = config.get('proposal_heatmap_temperature', 1.0)
    proposal_backbone = config.get('proposal_backbone', 'dilated_fcn')
    proposal_scale_head_init = config.get('proposal_scale_head_init', None)
    proposal_scale_residual_init = config.get(
        'proposal_scale_residual_init', None
    )
    proposal_entropy_loss_weight = config.get('proposal_entropy_loss_weight', 0.0)
    proposal_diversity_loss_weight = config.get('proposal_diversity_loss_weight', 0.0)
    proposal_mask_activation = config.get('proposal_mask_activation', 'softplus')
    proposal_min_mass = config.get('proposal_min_mass', 1e-3)
    proposal_min_mass_loss_weight = config.get('proposal_min_mass_loss_weight', 0.0)
    proposal_area_loss_weight = config.get('proposal_area_loss_weight', 0.0)
    proposal_overlap_loss_weight = config.get('proposal_overlap_loss_weight', 0.0)
    proposal_freeze_epoch = parse_optional_epoch(
        config.get('proposal_freeze_epoch', None),
        key='proposal_freeze_epoch',
    )
    proposal_freeze_target = str(
        config.get('proposal_freeze_target', 'full')
    ).strip().lower()
    if proposal_freeze_epoch is not None and proposal_freeze_target not in {
        'full', 'full_proposal', 'proposal', 'all',
        'heatmap', 'keypoint', 'keypoints', 'position', 'positions',
        'center', 'centers',
        'scale', 'scale_head',
    }:
        raise ValueError(
            "proposal_freeze_target must be 'heatmap', 'full', or 'scale' "
            f"when proposal_freeze_epoch is set, got {proposal_freeze_target!r}"
        )
    use_bg_shuffle = config.get('use_bg_shuffle', False)
    bg_shuffle_prob = float(config.get('bg_shuffle_prob', 1.0))
    bg_shuffle_start_epoch = int(config.get('bg_shuffle_start_epoch', 0))
    if bg_shuffle_prob < 0.0 or bg_shuffle_prob > 1.0:
        raise ValueError(f"bg_shuffle_prob must be in [0, 1], got {bg_shuffle_prob}")
    offset_warmup_epochs = int(config.get('offset_warmup_epochs', 0))
    offset_warmup_ramp_epochs = int(config.get('offset_warmup_ramp_epochs', 0))
    offset_warmup_force_framewise = bool(config.get('offset_warmup_force_framewise', True))
    offset_warmup_force_framewise_during_ramp = bool(
        config.get('offset_warmup_force_framewise_during_ramp', True)
    )
    if offset_warmup_epochs < 0 or offset_warmup_ramp_epochs < 0:
        raise ValueError("offset_warmup_epochs and offset_warmup_ramp_epochs must be non-negative")
    noisy_warmup_enabled = bool(config.get('noisy_warmup_enabled', True))

    # optimization
    warmup_epoch = config['warmup_epoch']
    recon_loss_type = config['recon_loss_type']
    beta_kl = config['beta_kl']
    beta_dyn = config['beta_dyn']
    beta_rec = config['beta_rec']
    beta_dyn_rec = config['beta_dyn_rec']
    kl_balance = config['kl_balance']  # balance between visual features and the other particle attributes
    num_static_frames = config['num_static_frames']  # frames for which kl is calculated w.r.t constant prior params
    train_enc_prior = config['train_enc_prior']

    # priors
    sigma = config['sigma']  # std for constant kp prior, leave at 1 for deterministic chamfer-kl
    scale_std = config['scale_std']
    offset_std = config['offset_std']
    obj_on_alpha = config['obj_on_alpha']  # transparency beta distribution "a"
    obj_on_beta = config['obj_on_beta']  # transparency beta distribution "b"

    # transformer - PINT
    pint_layers = config['pint_layers']
    pint_heads = config['pint_heads']
    pint_dim = config['pint_dim']
    predict_delta = config['predict_delta']  # dynamics module predicts the delta from previous step
    start_epoch = config['start_dyn_epoch']

    # Optional Route-A latent overshooting.  The ordinary reconstruction and
    # one-step dynamics losses still use ``timestep_horizon``.  When
    # overshooting is enabled we ask the dataset for a longer sequence and use
    # the tail only for multi-step position-prior KL targets.
    latent_overshooting_enabled = bool(
        config.get('latent_overshooting_enabled', False)
    )
    latent_overshooting_horizons = parse_latent_overshooting_horizons(
        config.get('latent_overshooting_horizons', [])
    )
    latent_overshooting_fields = config.get(
        'latent_overshooting_fields', ['position']
    )
    if isinstance(latent_overshooting_fields, str):
        latent_overshooting_fields = [
            field.strip()
            for field in latent_overshooting_fields.split(',')
            if field.strip()
        ]
    latent_overshooting_beta = float(
        config.get('latent_overshooting_beta', 0.0)
    )
    latent_overshooting_start_epoch = int(
        config.get('latent_overshooting_start_epoch', 10)
    )
    latent_overshooting_ramp_epochs = int(
        config.get('latent_overshooting_ramp_epochs', 5)
    )
    latent_overshooting_detach_anchor = bool(
        config.get(
            'latent_overshooting_detach_posterior_anchor',
            config.get('latent_overshooting_detach_anchor', True),
        )
    )
    latent_overshooting_detach_target = bool(
        config.get('latent_overshooting_detach_posterior_target', True)
    )
    position_prior_lag = int(config.get('position_prior_lag', timestep_horizon))
    max_overshooting_horizon = (
        max(latent_overshooting_horizons)
        if latent_overshooting_horizons
        else 0
    )
    timestep_horizon_extended = int(
        config.get(
            'timestep_horizon_extended',
            timestep_horizon + max_overshooting_horizon,
        )
    )
    if latent_overshooting_enabled:
        if 'position' not in latent_overshooting_fields:
            raise ValueError(
                "Only position latent overshooting is currently implemented; "
                "set latent_overshooting_fields to include 'position'."
            )
        if not latent_overshooting_horizons:
            raise ValueError(
                "latent_overshooting_enabled=true requires "
                "latent_overshooting_horizons."
            )
        min_extended = timestep_horizon + max_overshooting_horizon
        if timestep_horizon_extended < min_extended:
            raise ValueError(
                "timestep_horizon_extended must be at least "
                "timestep_horizon + max(latent_overshooting_horizons), got "
                f"{timestep_horizon_extended} < {min_extended}"
            )
        if position_prior_lag < 2:
            raise ValueError("position_prior_lag must be at least 2")
        if latent_overshooting_beta < 0:
            raise ValueError("latent_overshooting_beta must be non-negative")
    if interleaved_training:
        train_sequence_length = int(shooting_config["train_sequence_length"])
    else:
        train_sequence_length = (
            timestep_horizon_extended + 1
            if latent_overshooting_enabled
            else timestep_horizon + 1
        )

    # load data
    dataset = get_video_dataset(
        ds,
        root,
        seq_len=train_sequence_length,
        mode='train',
        image_size=image_size,
        dataset_kwargs=config.get('dataset_kwargs'),
    )
    dataloader = DataLoader(dataset, shuffle=True, batch_size=batch_size, num_workers=4, pin_memory=True,
                            drop_last=True)
    # model
    model = ObjectDynamicsDLP(cdim=ch, enc_channels=enc_channels, prior_channels=prior_channels,
                              image_size=image_size, n_kp=n_kp, learned_feature_dim=learned_feature_dim,
                              pad_mode=pad_mode, sigma=sigma,
                              dropout=dropout, patch_size=patch_size, n_kp_enc=n_kp_enc,
                              n_kp_prior=n_kp_prior, kp_range=kp_range, kp_activation=kp_activation,
                              anchor_s=anchor_s, use_resblock=use_resblock,
                              timestep_horizon=timestep_horizon,
                              num_static_frames=num_static_frames,
                              predict_delta=predict_delta,
                              scale_std=scale_std, offset_std=offset_std, obj_on_alpha=obj_on_alpha,
                              obj_on_beta=obj_on_beta, pint_layers=pint_layers, pint_heads=pint_heads,
                              pint_dim=pint_dim, use_correlation_heatmaps=use_correlation_heatmaps,
                              enable_enc_attn=enable_enc_attn, filtering_heuristic=filtering_heuristic,
                              use_depth=use_depth, use_transparency=use_transparency, use_scale=use_scale,
                              fixed_scale_value=fixed_scale_value, use_recentering=use_recentering,
                              recenter_update_position=recenter_update_position,
                              recenter_weight_mode=recenter_weight_mode,
                              scale_mode=scale_mode,
                              scale_decode_mode=scale_decode_mode,
                              scale_moment_factor=scale_moment_factor,
                              scale_moment_eps=scale_moment_eps,
                              scale_moment_detach=scale_moment_detach,
                              scale_min=scale_min,
                              scale_max=scale_max,
                              use_fg_derived_bg_mask=use_fg_derived_bg_mask,
                              use_sequence_shared_bg=use_sequence_shared_bg,
                              use_additive_composition=use_additive_composition,
                              composition_mode=composition_mode, content_mode=content_mode,
                              background_mode=background_mode,
                              use_fixed_background=use_fixed_background, fixed_bg_value=fixed_bg_value,
                              learn_fixed_background=learn_fixed_background,
                              learn_fixed_RGB_background=learn_fixed_RGB_background,
                              proposal_type=proposal_type,
                              proposal_selection_method=proposal_selection_method,
                              prior_proposal_selection_method=prior_proposal_selection_method,
                              n_proposal_candidates=n_proposal_candidates,
                              proposal_nms_iou_thresh=proposal_nms_iou_thresh,
                              proposal_nms_box_size_px=proposal_nms_box_size_px,
                              proposal_soft_tau=proposal_soft_tau,
                              proposal_soft_sinkhorn_iters=proposal_soft_sinkhorn_iters,
                              proposal_entmax_alpha=proposal_entmax_alpha,
                              proposal_entmax_tau=proposal_entmax_tau,
                              proposal_soft_nms_gamma=proposal_soft_nms_gamma,
                              proposal_soft_nms_sigma_px=proposal_soft_nms_sigma_px,
                              proposal_slot_attention_iters=proposal_slot_attention_iters,
                              proposal_slot_attention_dim=proposal_slot_attention_dim,
                              proposal_slot_attention_tau=proposal_slot_attention_tau,
                              proposal_slot_attention_use_position=proposal_slot_attention_use_position,
                              proposal_slot_attention_use_variance=proposal_slot_attention_use_variance,
                              proposal_slot_attention_use_score=proposal_slot_attention_use_score,
                              proposal_heatmap_temperature=proposal_heatmap_temperature,
                              proposal_backbone=proposal_backbone,
                              proposal_scale_head_init=proposal_scale_head_init,
                              proposal_scale_residual_init=proposal_scale_residual_init,
                              proposal_entropy_loss_weight=proposal_entropy_loss_weight,
                              proposal_diversity_loss_weight=proposal_diversity_loss_weight,
                              proposal_mask_activation=proposal_mask_activation,
                              proposal_min_mass=proposal_min_mass,
                              proposal_min_mass_loss_weight=proposal_min_mass_loss_weight,
                              proposal_area_loss_weight=proposal_area_loss_weight,
                              proposal_overlap_loss_weight=proposal_overlap_loss_weight,
                              dynamics_prior_type=dynamics_prior_type,
                              dynamics_temporal_relative_bias=dynamics_temporal_relative_bias,
                              dynamics_particle_index_bias=dynamics_particle_index_bias,
                              dynamics_relation_dim=dynamics_relation_dim,
                              dynamics_max_delta=dynamics_max_delta,
                              posterior_position_mode=posterior_position_mode,
                              posterior_logvar_parameterization=posterior_logvar_parameterization,
                              posterior_std_min_px=posterior_std_min_px,
                              posterior_std_init_px=posterior_std_init_px,
                              posterior_std_max_px=posterior_std_max_px,
                              tracking_position_source=tracking_position_source,
                              dataset_name=ds,
                              position_prior_type=position_prior_type,
                              dynamics_dt=dynamics_dt,
                              dynamics_relation_aggregation=dynamics_relation_aggregation,
                              dynamics_acceleration_bound_enabled=dynamics_acceleration_bound_enabled,
                              dynamics_max_acceleration_px=dynamics_max_acceleration_px,
                              dynamics_environment_enabled=dynamics_environment_enabled,
                              dynamics_environment_grid_size=dynamics_environment_grid_size,
                              dynamics_pair_bias_hidden_dim=dynamics_pair_bias_hidden_dim,
                              dynamics_pair_bias_symmetric=dynamics_pair_bias_symmetric,
                              dynamics_pair_bias_max_abs=dynamics_pair_bias_max_abs,
                              dynamics_pair_bias_num_layers=dynamics_pair_bias_num_layers,
                              dynamics_pair_bias_detach_static=dynamics_pair_bias_detach_static,
                              dynamics_pair_bias_content_norm=dynamics_pair_bias_content_norm,
                              velocity_smoother_type=velocity_smoother_type,
                              velocity_smoother_mode=velocity_smoother_mode,
                              velocity_smoother_d_model=velocity_smoother_d_model,
                              velocity_smoother_d_state=velocity_smoother_d_state,
                              velocity_smoother_n_layers=velocity_smoother_n_layers,
                              velocity_smoother_dropout=velocity_smoother_dropout,
                              velocity_smoother_residual_init=velocity_smoother_residual_init,
                              velocity_smoother_fir_window=velocity_smoother_fir_window,
                              collision_transition_mode=collision_transition_mode,
                              collision_bounded_residual_use_eta=collision_bounded_residual_use_eta,
                              collision_bounded_residual_eta_mode=collision_bounded_residual_eta_mode,
                              collision_bounded_residual_eta_min_px=collision_bounded_residual_eta_min_px,
                              collision_bounded_residual_eta_max_px=collision_bounded_residual_eta_max_px,
                              collision_bounded_residual_eta_init_px=collision_bounded_residual_eta_init_px,
                              collision_use_scale_features=collision_use_scale_features,
                              collision_use_content_features=collision_use_content_features,
                              collision_use_velocity_features=collision_use_velocity_features,
                              position_bound_loss_weight=position_bound_loss_weight,
                              attribute_prior_type=attribute_prior_type).to(device)
    print(model.info())
    if use_bg_shuffle:
        print(f"background shuffle enabled: prob={bg_shuffle_prob}, start_epoch={bg_shuffle_start_epoch}")

    # prepare saving location
    run_name = f'{ds}_ddlp' + run_prefix
    configured_output_dir = config.get('output_dir')
    if configured_output_dir:
        log_dir = str(Path(configured_output_dir).expanduser().resolve())
    else:
        log_dir = prepare_logdir(runname=run_name, src_dir='./outputs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    fig_dir = os.path.join(log_dir, 'figures')
    save_dir = os.path.join(log_dir, 'saves')
    # Matrix runs provide an explicit output directory instead of going
    # through prepare_logdir(), so create the same required subdirectories.
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    save_config(log_dir, hparams)

    # prepare loss functions
    if recon_loss_type == "vgg":
        recon_loss_func = VGGDistance(device=device)
    else:
        recon_loss_func = calc_reconstruction_loss

    # optimizer and scheduler
    optimizer = optim.Adam(model.get_parameters(), lr=lr, betas=adam_betas, eps=adam_eps, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=scheduler_gamma, verbose=True)
    train_start_epoch = 0
    resume_iteration = None
    resume_optimizer_step = None

    # load pretrained model
    if load_model and pretrained_path is not None:
        try:
            checkpoint = torch.load(pretrained_path, map_location=device)
            if checkpoint_load_mode == 'weights_only':
                state_dict = (
                    checkpoint['model_state_dict']
                    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint
                    else checkpoint
                )
                (
                    state_dict,
                    skipped_shape_mismatch,
                    skipped_missing_target,
                ) = (
                    _filter_checkpoint_state_dict_for_weights_only(
                        state_dict,
                        model,
                        ignore_shape_mismatch=ignore_incompatible_checkpoint_shapes,
                        exclude_prefixes=checkpoint_exclude_prefixes,
                    )
                )
                incompatible = model.load_state_dict(state_dict, strict=False)
                allowed_missing_prefixes = (
                    'position_dyn_module.',
                    'dyn_module.',
                    'attribute_dyn_module.',
                ) + checkpoint_exclude_prefixes
                unexpected_missing = [
                    key for key in incompatible.missing_keys
                    if not key.startswith(allowed_missing_prefixes)
                ]
                if unexpected_missing or incompatible.unexpected_keys:
                    raise ValueError(
                        "Unexpected checkpoint incompatibility in weights-only mode. "
                        f"missing={unexpected_missing}, "
                        f"unexpected={incompatible.unexpected_keys}"
                    )
                if reset_posterior_logvar_on_load:
                    model.reset_position_logvar_outputs()
                train_start_epoch = 0
                resume_iteration = None
                resume_optimizer_step = None
                print("Loaded checkpoint weights only; optimizer, scheduler, and epoch were reset.")
                print(f"  - initialized new keys: {incompatible.missing_keys}")
                if skipped_shape_mismatch:
                    print(
                        "  - skipped shape-mismatched checkpoint tensors: "
                        f"{skipped_shape_mismatch}"
                    )
                if skipped_missing_target:
                    print(
                        "  - skipped source-only checkpoint tensors: "
                        f"{skipped_missing_target}"
                    )
            # Support both old format (state_dict only) and new format (full checkpoint)
            elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # NEW FORMAT: Full checkpoint with optimizer and scheduler states
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                checkpoint_epoch = checkpoint.get('epoch', -1)
                if checkpoint_epoch is None:
                    checkpoint_epoch = -1
                train_start_epoch = int(checkpoint_epoch) + 1
                if checkpoint.get('iteration', None) is not None:
                    resume_iteration = int(checkpoint['iteration'])
                if checkpoint.get('optimizer_step', None) is not None:
                    resume_optimizer_step = int(checkpoint['optimizer_step'])
                print(f"✓ Loaded complete checkpoint from epoch {checkpoint_epoch}")
                print(f"  - Model weights: ✓")
                print(f"  - Optimizer state: ✓")
                print(f"  - Scheduler state: ✓ (LR will continue from checkpoint)")
                if resume_iteration is not None:
                    print(f"  - Iteration state: ✓ (iteration={resume_iteration})")
                else:
                    print("  - Iteration state: ✗ (will infer from epoch count)")
                if resume_optimizer_step is not None:
                    print(
                        "  - Optimizer step: ✓ "
                        f"(optimizer_step={resume_optimizer_step})"
                    )
                print(f"  - Training will resume at epoch {train_start_epoch}")
            else:
                # OLD FORMAT: Only model state_dict (no optimizer/scheduler)
                model.load_state_dict(checkpoint)
                print("⚠ Loaded checkpoint (OLD FORMAT)")
                print(f"  - Model weights: ✓")
                print(f"  - Optimizer state: ✗ (optimizer will restart)")
                print(f"  - Scheduler state: ✗ (scheduler will restart)")
                print(f"  ⚠ WARNING: Learning rate will restart from config value (lr={lr})")
                
                # Check if lr looks like an unadjusted default value
                # Most DDLP configs use 0.0002 as default, or values >= 1e-4
                if lr >= 1e-4:
                    print(f"\n{'='*70}")
                    print(f"ERROR: Cannot resume training from old checkpoint with default lr!")
                    print(f"{'='*70}")
                    print(f"Current lr in config: {lr}")
                    print(f"This appears to be an unadjusted default learning rate.")
                    print(f"\nWhen resuming from an old checkpoint without scheduler state,")
                    print(f"you MUST manually adjust the learning rate to account for decay.")
                    print(f"\nTo fix this:")
                    print(f"  1. Calculate expected lr after N epochs: lr_new = lr × (scheduler_gamma^N)")
                    print(f"  2. Update 'lr' in your config file")
                    print(f"  3. Example: For epoch 50, lr = 0.0002 × (0.95^50) ≈ 1.54e-06")
                    print(f"\nAlternatively, to use this checkpoint for evaluation only,")
                    print(f"use a different script (not train_ddlp.py)")
                    print(f"{'='*70}")
                    raise ValueError("Learning rate not adjusted for checkpoint resuming. See error message above.")
                else:
                    print(f"  ✓ Learning rate appears to be adjusted for resuming (lr={lr})")
        except ValueError:
            # Re-raise ValueError to stop execution
            raise
        except Exception as exc:
            raise RuntimeError(
                f"failed to load model checkpoint: {pretrained_path}"
            ) from exc

    # log statistics
    losses = []
    losses_rec = []
    losses_kl = []
    losses_kl_kp = []
    losses_kl_feat = []
    losses_kl_dyn = []
    losses_kl_scale = []
    losses_kl_depth = []
    losses_kl_obj_on = []
    losses_latent_overshooting = []
    losses_latent_overshooting_weight = []
    losses_shooting_anchor_kl = []
    losses_shooting_anchor_displacement = []

    # initialize validation statistics
    valid_loss = best_valid_loss = 1e8
    valid_losses = []
    best_valid_epoch = 0

    # save PSNR values of the reconstruction
    psnrs = []

    # image metrics
    if eval_im_metrics:
        val_lpipss = []
        best_val_lpips_epoch = 0
        val_lpips = best_val_lpips = 1e8

    # iteration counter for discounting, we warm-up the dynamics loss
    iter_per_epoch = len(dataloader) // gradient_accumulation_steps
    if train_steps_per_epoch is not None:
        iter_per_epoch = min(iter_per_epoch, train_steps_per_epoch)
    if iter_per_epoch <= 0:
        raise ValueError(
            "The dataloader must provide at least one complete gradient "
            "accumulation group per epoch"
        )
    dynamics_warmup_iters = max(warmup_epoch, 1) * max(10_000, iter_per_epoch)
    iter_per_step = dynamics_warmup_iters // timestep_horizon
    max_iterations_per_step = [iter_per_step * (i + 1) for i in range(timestep_horizon)]
    if resume_iteration is not None:
        iteration = resume_iteration
    else:
        # Fallback for checkpoints that do not store iteration yet.
        # We increment iteration once per batch when epoch >= start_epoch.
        resumed_dyn_epochs = max(0, train_start_epoch - start_epoch)
        iteration = resumed_dyn_epochs * iter_per_epoch
    if resume_optimizer_step is not None:
        optimizer_step = resume_optimizer_step
    else:
        optimizer_step = train_start_epoch * iter_per_epoch

    checkpoint_metadata = {
        'training_stage': training_stage,
        'probabilistic_regime': probabilistic_regime,
    }
    if interleaved_training:
        checkpoint_metadata['shooting_config'] = dict(shooting_config)
    checkpoint_alias_prefix = (
        'stage1_sparse_ms' if interleaved_training else 'stage1_native'
    )

    if train_start_epoch >= num_epochs:
        print(f"Checkpoint already reached epoch {train_start_epoch - 1}, "
              f"which is >= num_epochs-1 ({num_epochs - 1}). Nothing to train.")
        return model

    if train_start_epoch > 0:
        print(f"Resuming loop from epoch {train_start_epoch} with iteration={iteration}")

    proposal_freeze_last_active = None
    proposal_context_last_message = None
    proposal_context_configured = str(
        config.get('proposal_context_mode', 'none')
    ).strip().lower() not in {'', 'none', 'off', 'false', 'disabled', 'legacy', 'first_frame'}
    last_completed_epoch = train_start_epoch - 1
    for epoch in range(train_start_epoch, num_epochs):
        if max_train_steps is not None and optimizer_step >= max_train_steps:
            print(
                f"Reached max_train_steps={max_train_steps}; stopping before "
                f"epoch {epoch}."
            )
            break
        model.train()
        proposal_context_indices = proposal_context_indices_for_epoch(
            config, epoch, sequence_length=timestep_horizon + 1
        )
        proposal_context_aggregate = config.get('proposal_context_aggregate', 'pool_nms')
        proposal_context_scale_source = config.get(
            'proposal_context_scale_source', 'selected_context'
        )
        proposal_freeze_active = (
            proposal_freeze_epoch is not None
            and epoch >= proposal_freeze_epoch
        )
        if proposal_freeze_epoch is not None:
            freeze_status = model.set_proposal_freeze(
                freeze=proposal_freeze_active,
                target=proposal_freeze_target,
            )
            if proposal_freeze_active != proposal_freeze_last_active:
                msg = (
                    "proposal freeze "
                    f"active={proposal_freeze_active}, "
                    f"target={freeze_status['target']}, "
                    f"applied={freeze_status['applied']}, "
                    f"params={freeze_status['num_parameters']}"
                )
                if freeze_status.get("reason"):
                    msg += f", reason={freeze_status['reason']}"
                print(msg)
                log_line(log_dir, msg + "\n")
            proposal_freeze_last_active = proposal_freeze_active
        batch_losses = []
        batch_losses_rec = []
        batch_losses_kl = []
        batch_losses_kl_kp = []
        batch_losses_kl_feat = []
        batch_losses_kl_dyn = []
        batch_losses_kl_scale = []
        batch_losses_kl_depth = []
        batch_losses_kl_obj_on = []
        batch_losses_latent_overshooting = []
        batch_losses_latent_overshooting_weight = []
        batch_losses_shooting_anchor_kl = []
        batch_losses_shooting_anchor_displacement = []
        batch_psnrs = []

        epoch_step_limit = iter_per_epoch
        if max_train_steps is not None:
            epoch_step_limit = min(
                epoch_step_limit, max_train_steps - optimizer_step
            )
        epoch_microbatch_limit = (
            epoch_step_limit * gradient_accumulation_steps
        )
        pbar = tqdm(total=epoch_step_limit)
        optimizer.zero_grad()
        for batch_index, batch in enumerate(dataloader):
            if batch_index >= epoch_microbatch_limit:
                break

            # prepare model inputs
            x_full = batch[0].to(device) # get video of size [batch_size, seq_len, ch, h, w]
            x = x_full[:, :timestep_horizon + 1].contiguous()
            x_prior = x  # the input image to the prior is the same as the posterior
            if posterior_stochastic_start_epoch is None:
                deterministic_this_epoch = deterministic_model
            else:
                deterministic_this_epoch = (
                    epoch < posterior_stochastic_start_epoch
                )
            noisy = (
                noisy_warmup_enabled
                and
                (not deterministic_this_epoch)
                and (epoch < (warmup_epoch + 1))
            )
            if sequence_encoder_mode == 'tracking':
                use_tracking_encoder = True
            elif sequence_encoder_mode == 'framewise':
                use_tracking_encoder = False
            else:
                # legacy behavior ties tracking to start_dyn_epoch
                use_tracking_encoder = (epoch >= start_epoch)
            offset_scale = offset_scale_for_epoch(
                epoch, disabled_epochs=offset_warmup_epochs,
                ramp_epochs=offset_warmup_ramp_epochs
            )
            if offset_warmup_force_framewise:
                if epoch < offset_warmup_epochs:
                    use_tracking_encoder = False
                elif (
                    offset_warmup_force_framewise_during_ramp
                    and offset_scale < 1.0
                ):
                    use_tracking_encoder = False

            if proposal_context_configured:
                proposal_context_message = proposal_context_log_message(
                    config,
                    epoch,
                    sequence_length=timestep_horizon + 1,
                    use_tracking_encoder=use_tracking_encoder,
                )
                if proposal_context_message != proposal_context_last_message:
                    print(proposal_context_message)
                    log_line(log_dir, proposal_context_message + "\n")
                    proposal_context_last_message = proposal_context_message

            if dynamics_mode == 'none':
                run_dynamics = False
            elif dynamics_mode in ('always', 'on', 'true'):
                run_dynamics = True
            else:
                # scheduled + legacy default
                run_dynamics = (epoch >= start_epoch)
            beta_dyn_epoch = dynamics_beta_for_epoch(
                epoch,
                beta_dyn,
                start_epoch=start_epoch,
                ramp_epochs=beta_dyn_ramp_epochs,
            )

            apply_bg_shuffle = (
                use_bg_shuffle and
                (not use_sequence_shared_bg) and
                epoch >= bg_shuffle_start_epoch and
                np.random.rand() < bg_shuffle_prob
            )
            
            if run_dynamics:
                discount = iteration / torch.tensor(max_iterations_per_step, device=x.device)
                discount = discount.clamp(0.0, 1.0)
            else:
                discount_factor = 0.0
                discount = discount_factor * torch.ones(size=(timestep_horizon,), device=x.device)

            if interleaved_training and run_dynamics:
                x = x_full[:, :train_sequence_length].contiguous()
                x_prior = x
                model_output, all_losses = interleaved_forward_and_loss(
                    model,
                    x,
                    resolved_config=shooting_config,
                    deterministic=deterministic_this_epoch,
                    warmup=(epoch < warmup_epoch),
                    noisy=noisy,
                    train_enc_prior=train_enc_prior,
                    num_static_frames=num_static_frames,
                    apply_bg_shuffle=apply_bg_shuffle,
                    offset_scale=offset_scale,
                    beta_kl=beta_kl,
                    beta_dyn=beta_dyn_epoch,
                    beta_rec=beta_rec,
                    beta_dyn_rec=beta_dyn_rec,
                    kl_balance=kl_balance,
                    recon_loss_type=recon_loss_type,
                    recon_loss_func=recon_loss_func,
                    dynamic_discount=discount,
                    proposal_context_indices=proposal_context_indices,
                    proposal_context_aggregate=proposal_context_aggregate,
                    proposal_context_scale_source=(
                        proposal_context_scale_source
                    ),
                )
            else:
                # Native DDLP path, retained byte-for-byte in objective
                # semantics for baseline and pre-dynamics warmup epochs.
                model_output = model(
                    x,
                    x_prior=x_prior,
                    deterministic=deterministic_this_epoch,
                    warmup=(epoch < warmup_epoch),
                    noisy=noisy,
                    bg_masks_from_fg=False,
                    forward_dyn=run_dynamics,
                    train_enc_prior=train_enc_prior,
                    num_static_frames=num_static_frames,
                    apply_bg_shuffle=apply_bg_shuffle,
                    use_tracking_encoder=use_tracking_encoder,
                    run_dynamics=run_dynamics,
                    offset_scale=offset_scale,
                    proposal_context_indices=proposal_context_indices,
                    proposal_context_aggregate=proposal_context_aggregate,
                    proposal_context_scale_source=(
                        proposal_context_scale_source
                    ),
                )
                if run_dynamics:
                    all_losses = model.calc_elbo(
                        x,
                        model_output,
                        warmup=(epoch < warmup_epoch),
                        beta_kl=beta_kl,
                        beta_dyn=beta_dyn_epoch,
                        beta_rec=beta_rec,
                        kl_balance=kl_balance,
                        dynamic_discount=discount,
                        recon_loss_type=recon_loss_type,
                        recon_loss_func=recon_loss_func,
                        beta_dyn_rec=beta_dyn_rec,
                        num_static=num_static_frames,
                        noisy=noisy,
                    )
                else:
                    all_losses = model.calc_elbo_static(
                        x,
                        model_output,
                        warmup=(epoch < warmup_epoch),
                        beta_kl=beta_kl,
                        beta_dyn=beta_dyn,
                        beta_rec=beta_rec,
                        kl_balance=kl_balance,
                        dynamic_discount=discount,
                        recon_loss_type=recon_loss_type,
                        recon_loss_func=recon_loss_func,
                        noisy=noisy,
                    )

            latent_overshooting_weight = 0.0
            latent_overshooting_loss = torch.zeros(
                (), device=x.device, dtype=all_losses['loss'].dtype
            )
            if latent_overshooting_enabled and run_dynamics:
                latent_overshooting_weight = latent_overshooting_weight_for_epoch(
                    epoch,
                    start_dyn_epoch=start_epoch,
                    latent_overshooting_start_epoch=(
                        latent_overshooting_start_epoch
                    ),
                    latent_overshooting_ramp_epochs=(
                        latent_overshooting_ramp_epochs
                    ),
                    latent_overshooting_beta=latent_overshooting_beta,
                    beta_dyn_effective=beta_dyn_epoch,
                )
                if latent_overshooting_weight > 0.0:
                    extended_output = model(
                        x_full,
                        x_prior=x_full,
                        deterministic=deterministic_this_epoch,
                        warmup=(epoch < warmup_epoch),
                        noisy=noisy,
                        bg_masks_from_fg=False,
                        forward_dyn=False,
                        train_enc_prior=train_enc_prior,
                        num_static_frames=num_static_frames,
                        apply_bg_shuffle=apply_bg_shuffle,
                        use_tracking_encoder=use_tracking_encoder,
                        run_dynamics=False,
                        offset_scale=offset_scale,
                        proposal_context_indices=proposal_context_indices,
                        proposal_context_aggregate=proposal_context_aggregate,
                        proposal_context_scale_source=proposal_context_scale_source,
                    )
                    (
                        latent_overshooting_loss,
                        latent_overshooting_logs,
                    ) = calc_position_latent_overshooting_kl(
                        model,
                        x_full,
                        extended_output,
                        horizons=latent_overshooting_horizons,
                        num_static=num_static_frames,
                        position_prior_lag=position_prior_lag,
                        detach_posterior_anchor=(
                            latent_overshooting_detach_anchor
                        ),
                        detach_posterior_target=(
                            latent_overshooting_detach_target
                        ),
                    )
                    all_losses.update(latent_overshooting_logs)
                    all_losses['loss'] = (
                        all_losses['loss']
                        + float(latent_overshooting_weight)
                        * latent_overshooting_loss
                    )
                    all_losses['latent_overshooting_weight'] = torch.tensor(
                        latent_overshooting_weight,
                        device=x.device,
                        dtype=latent_overshooting_loss.dtype,
                    )
                    del extended_output
                else:
                    all_losses['latent_overshooting_kl'] = (
                        latent_overshooting_loss.detach()
                    )
                    all_losses['latent_overshooting_weight'] = torch.zeros(
                        (), device=x.device, dtype=latent_overshooting_loss.dtype
                    )
            elif latent_overshooting_enabled:
                all_losses['latent_overshooting_kl'] = (
                    latent_overshooting_loss.detach()
                )
                all_losses['latent_overshooting_weight'] = torch.zeros(
                    (), device=x.device, dtype=latent_overshooting_loss.dtype
                )

            loss = all_losses['loss']
            (loss / float(gradient_accumulation_steps)).backward()
            accumulation_boundary = (
                (batch_index + 1) % gradient_accumulation_steps == 0
            )
            if accumulation_boundary:
                optimizer.step()
                optimizer.zero_grad()
                optimizer_step += 1
                if run_dynamics:
                    iteration += 1
                pbar.update(1)

            # output for logging and plotting
            mu_p = model_output['kp_p']
            z_base = model_output['z_base']
            mu_offset = model_output['mu_offset']
            logvar_offset = model_output['logvar_offset']
            rec_x = model_output['rec']
            mu_scale = model_output['mu_scale']
            z_scale_decode = model_output.get('z_scale_decode', mu_scale)
            z_scale_static = model_output.get('z_scale_static', None)
            mu_depth = model_output['mu_depth']
            
            # object stuff
            dec_objects_original = model_output['dec_objects_original']
            cropped_objects_original = model_output['cropped_objects_original']
            obj_on = model_output['obj_on']  # [batch_size, n_kp]
            alpha_masks = model_output['alpha_masks']  # [batch_size, n_kp, 1, h, w]

            # gather losses
            psnr = all_losses['psnr']
            obj_on_l1 = all_losses['obj_on_l1']
            loss_kl = all_losses['kl']
            loss_kl_dyn = all_losses['kl_dyn']
            loss_rec = all_losses['loss_rec']
            loss_kl_kp = all_losses['loss_kl_kp']
            loss_kl_feat = all_losses['loss_kl_feat']
            loss_kl_scale = all_losses['loss_kl_scale']
            loss_kl_depth = all_losses['loss_kl_depth']
            loss_kl_obj_on = all_losses['loss_kl_obj_on']
            loss_latent_overshooting = all_losses.get(
                'latent_overshooting_kl',
                torch.zeros((), device=x.device, dtype=loss.dtype),
            )
            latent_overshooting_weight_tensor = all_losses.get(
                'latent_overshooting_weight',
                torch.zeros((), device=x.device, dtype=loss.dtype),
            )

            x = x.view(-1, *x.shape[2:])
            x_prior = x_prior.view(-1, *x_prior.shape[2:])
            
            # for plotting, confidence calculation
            mu_tot = z_base + mu_offset
            logvar_tot = logvar_offset
            
            # log
            batch_psnrs.append(psnr.data.cpu().item())
            batch_losses.append(loss.data.cpu().item())
            batch_losses_rec.append(loss_rec.data.cpu().item())
            batch_losses_kl.append(loss_kl.data.cpu().item())
            batch_losses_kl_kp.append(loss_kl_kp.data.cpu().item())
            batch_losses_kl_feat.append(loss_kl_feat.data.cpu().item())
            batch_losses_kl_dyn.append(loss_kl_dyn.data.cpu().item())
            batch_losses_kl_scale.append(loss_kl_scale.data.cpu().item())
            batch_losses_kl_depth.append(loss_kl_depth.data.cpu().item())
            batch_losses_kl_obj_on.append(loss_kl_obj_on.data.cpu().item())
            batch_losses_latent_overshooting.append(
                loss_latent_overshooting.data.cpu().item()
            )
            batch_losses_latent_overshooting_weight.append(
                latent_overshooting_weight_tensor.data.cpu().item()
            )
            if interleaved_training and run_dynamics:
                batch_losses_shooting_anchor_kl.append(
                    all_losses['shooting_anchor_kl'].detach().cpu().item()
                )
                batch_losses_shooting_anchor_displacement.append(
                    all_losses['shooting_anchor_displacement']
                    .detach().cpu().item()
                )
            
            # progress bar
            if epoch < warmup_epoch:
                pbar.set_description_str(f'epoch #{epoch} (warmup)')
            elif noisy:
                pbar.set_description_str(f'epoch #{epoch} (noisy)')
            else:
                pbar.set_description_str(f'epoch #{epoch}')
            pbar.set_postfix(loss=loss.data.cpu().item(), rec=loss_rec.data.cpu().item(),
                             kl=loss_kl.data.cpu().item(), on_l1=obj_on_l1.cpu().item(),
                             kl_dyn=loss_kl_dyn.data.cpu().item(),
                             kl_over=loss_latent_overshooting.data.cpu().item())
            
            # break  # for debug
        
        pbar.close()
        last_completed_epoch = epoch

        # epoch-wise logging
        losses.append(np.mean(batch_losses))
        losses_rec.append(np.mean(batch_losses_rec))
        losses_kl.append(np.mean(batch_losses_kl))
        losses_kl_kp.append(np.mean(batch_losses_kl_kp))
        losses_kl_feat.append(np.mean(batch_losses_kl_feat))
        losses_kl_dyn.append(np.mean(batch_losses_kl_dyn))
        losses_kl_scale.append(np.mean(batch_losses_kl_scale))
        losses_kl_depth.append(np.mean(batch_losses_kl_depth))
        losses_kl_obj_on.append(np.mean(batch_losses_kl_obj_on))
        losses_latent_overshooting.append(
            np.mean(batch_losses_latent_overshooting)
            if batch_losses_latent_overshooting
            else 0.0
        )
        losses_latent_overshooting_weight.append(
            np.mean(batch_losses_latent_overshooting_weight)
            if batch_losses_latent_overshooting_weight
            else 0.0
        )
        losses_shooting_anchor_kl.append(
            np.mean(batch_losses_shooting_anchor_kl)
            if batch_losses_shooting_anchor_kl
            else 0.0
        )
        losses_shooting_anchor_displacement.append(
            np.mean(batch_losses_shooting_anchor_displacement)
            if batch_losses_shooting_anchor_displacement
            else 0.0
        )
        if len(batch_psnrs) > 0:
            psnrs.append(np.mean(batch_psnrs))
            
        # scheduler
        scheduler.step()

        # epoch summary
        log_str = f'epoch {epoch} summary\n'
        log_str += f'loss: {losses[-1]:.3f}, rec: {losses_rec[-1]:.3f}, kl: {losses_kl[-1]:.3f}\n'
        log_str += f'kl_balance: {kl_balance:.3f}, kl_kp: {losses_kl_kp[-1]:.3f}, kl_feat: {losses_kl_feat[-1]:.3f}\n'
        log_str += f'kl_scale: {losses_kl_scale[-1]:.3f}, kl_depth: {losses_kl_depth[-1]:.3f}, kl_obj_on: {losses_kl_obj_on[-1]:.3f}\n'
        log_str += f'kl_dyn: {losses_kl_dyn[-1]:.3f}\n'
        log_str += f'beta_dyn_effective: {dynamics_beta_for_epoch(epoch, beta_dyn, start_epoch, beta_dyn_ramp_epochs):.6f}\n'
        if latent_overshooting_enabled:
            log_str += (
                f'latent_overshooting_kl: '
                f'{losses_latent_overshooting[-1]:.3f}, '
                f'weight: {losses_latent_overshooting_weight[-1]:.6f}, '
                f'horizons: {latent_overshooting_horizons}, '
                f'position_prior_lag: {position_prior_lag}, '
                f'timestep_horizon_extended: {timestep_horizon_extended}\n'
            )
        if interleaved_training:
            log_str += (
                'shooting anchor KL/displacement: '
                f'{losses_shooting_anchor_kl[-1]:.3f} / '
                f'{losses_shooting_anchor_displacement[-1]:.3f}, '
                f'spacing: {shooting_config["shooting_anchor_spacing"]}, '
                f'optimizer_step: {optimizer_step}\n'
            )
        if proposal_freeze_epoch is not None:
            log_str += (
                f'proposal_freeze: active={proposal_freeze_active}, '
                f'target={proposal_freeze_target}, '
                f'epoch={proposal_freeze_epoch}\n'
            )
        log_str += f'mu max: {mu_tot.max()}, mu min: {mu_tot.min()}\n'
        log_str += f'mu offset max: {mu_offset.max()}, mu offset min: {mu_offset.min()}\n'
        log_str += f'offset scale: {offset_scale:.3f}\n'
        log_str += f'val loss (freq: {eval_epoch_freq}): {valid_loss:.3f},' \
                   f' best: {best_valid_loss:.3f} @ epoch: {best_valid_epoch}\n'
        if obj_on is not None:
            log_str += f'obj_on max: {obj_on.max()}, obj_on min: {obj_on.min()}\n'
            scale_norm = model.fg_module._scale_logits_to_norm(mu_scale)
            scale_decode_norm = model.fg_module._scale_logits_to_norm(z_scale_decode)
            log_str += f'scale max: {scale_norm.max()}, scale min: {scale_norm.min()}\n'
            log_str += f'decode scale max: {scale_decode_norm.max()}, decode scale min: {scale_decode_norm.min()}\n'
            if z_scale_static is not None:
                scale_static_norm = model.fg_module._scale_logits_to_norm(z_scale_static)
                log_str += f'static scale max: {scale_static_norm.max()}, static scale min: {scale_static_norm.min()}\n'
            if 'scale_temporal_var_raw' in model_output:
                log_str += (
                    f'scale temporal var raw/decode: '
                    f'{model_output["scale_temporal_var_raw"].detach().item():.6f} / '
                    f'{model_output["scale_temporal_var_decode"].detach().item():.6f}\n'
                )
            log_str += f'depth max: {mu_depth.max()}, depth min: {mu_depth.min()}\n'
        dynamics_diagnostics = model_output.get(
            "dynamics_diagnostics", {}
        )
        if "pair_attention_bias_abs_mean" in dynamics_diagnostics:
            log_str += (
                "pair attention bias |mean|/max: "
                f'{dynamics_diagnostics["pair_attention_bias_abs_mean"].detach().item():.6f} / '
                f'{dynamics_diagnostics["pair_attention_bias_abs_max"].detach().item():.6f}\n'
            )
        if eval_im_metrics:
            log_str += f'val lpips (freq: {eval_epoch_freq}): {val_lpips:.3f},' \
                       f' best: {best_val_lpips:.3f} @ epoch: {best_val_lpips_epoch}\n'
        print(log_str)
        log_line(log_dir, log_str)

        # evaluation and plotting
        if epoch % eval_epoch_freq == 0 or epoch == num_epochs - 1:
            
            # for plotting purposes
            mu_plot = mu_tot.clamp(min=kp_range[0], max=kp_range[1])
            max_imgs = 8
            
            # plot keypoints for posterior and prior
            img_with_kp = plot_keypoints_on_image_batch(
                mu_plot, x, radius=3,
                thickness=1, max_imgs=max_imgs, 
                kp_range=kp_range
            )
            img_with_kp_p = plot_keypoints_on_image_batch(
                mu_p, x_prior, radius=3, thickness=1, 
                max_imgs=max_imgs,
                kp_range=kp_range
            )

            # top-k
            with torch.no_grad():
                logvar_sum = logvar_tot.sum(-1) * obj_on  # [bs, n_kp]
                logvar_topk = torch.topk(logvar_sum, k=topk, dim=-1, largest=False)
                indices = logvar_topk[1]  # [batch_size, topk]
                batch_indices = torch.arange(mu_tot.shape[0]).view(-1, 1).to(mu_tot.device)
                topk_kp = mu_tot[batch_indices, indices]
                # bounding boxes
                bb_scores = -1 * logvar_sum
                hard_threshold = None

            # plot bounding boxes using top-k keypoints and their corresponding scales, with NMS
            kp_batch = mu_plot
            scale_batch = model.fg_module._scale_logits_to_norm(z_scale_decode)
            img_with_masks_nms, nms_ind = plot_bb_on_image_batch_from_z_scale_nms(
                kp_batch, scale_batch, x,
                scores=bb_scores,
                iou_thresh=iou_thresh,
                thickness=1, max_imgs=max_imgs,
                hard_thresh=hard_threshold,
                scale_normalized=True
            )
            alpha_masks = torch.where(alpha_masks < 0.05, 0.0, 1.0)
            img_with_masks_alpha_nms, _ = plot_bb_on_image_batch_from_masks_nms(
                alpha_masks, x, scores=bb_scores,
                iou_thresh=iou_thresh, thickness=1,
                max_imgs=max_imgs,
                hard_thresh=hard_threshold
            )

            # hard_thresh: a general threshold for bb scores (set None to not use it)
            bb_str = f'bb scores: max: {bb_scores.max():.2f}, min: {bb_scores.min():.2f},' \
                     f' mean: {bb_scores.mean():.2f}\n'
            print(bb_str)
            log_line(log_dir, bb_str)
            img_with_kp_topk = plot_keypoints_on_image_batch(
                topk_kp.clamp(min=kp_range[0], max=kp_range[1]), x,
                radius=3, thickness=1, max_imgs=max_imgs,
                kp_range=kp_range
            )
            dec_objects = model_output['dec_objects']
            bg = model_output['bg']
            vutils.save_image(torch.cat([
                x[:max_imgs, -3:], img_with_kp[:max_imgs, -3:].to(device),
                rec_x[:max_imgs, -3:], img_with_kp_p[:max_imgs, -3:].to(device),
                img_with_kp_topk[:max_imgs, -3:].to(device),
                dec_objects[:max_imgs, -3:],
                img_with_masks_nms[:max_imgs, -3:].to(device),
                img_with_masks_alpha_nms[:max_imgs, -3:].to(device),
                bg[:max_imgs, -3:]
                ], dim=0
            ).data.cpu(), 
            '{}/image_{}.jpg'.format(fig_dir, epoch), nrow=8, pad_value=1)

            with torch.no_grad():
                dec_objects_alpha, dec_objects_rgb = torch.split(dec_objects_original, [1, 3], dim=2)
                dec_objects_alpha = dec_objects_alpha.reshape(-1, *dec_objects_alpha.shape[2:])
                dec_objects_rgb = dec_objects_rgb.reshape(-1, *dec_objects_rgb.shape[2:])
                cropped_objects_original = cropped_objects_original.clone().reshape(-1, 3,
                                                                                    cropped_objects_original.shape[
                                                                                        -1],
                                                                                    cropped_objects_original.shape[
                                                                                        -1])
                if cropped_objects_original.shape[-1] != dec_objects_rgb.shape[-1]:
                    cropped_objects_original = F.interpolate(cropped_objects_original,
                                                             size=dec_objects_rgb.shape[-1],
                                                             align_corners=False, mode='bilinear')
                dec_alpha_vis = dec_objects_alpha.repeat(1, 3, 1, 1)
                bg_rgb = bg.mean(dim=(-2, -1), keepdim=True)
                bg_rgb = bg_rgb.unsqueeze(1).expand(-1, dec_objects_original.shape[1], -1, -1, -1)
                bg_rgb = bg_rgb.reshape(-1, bg_rgb.shape[-3], 1, 1)
                fg_residual = (dec_objects_alpha * (dec_objects_rgb - bg_rgb).abs()).clamp(0, 1)
            vutils.save_image(
                torch.cat([
                    cropped_objects_original[:max_imgs * 2, -3:],
                    dec_objects_rgb[:max_imgs * 2, -3:],
                    dec_alpha_vis[:max_imgs * 2, -3:],
                    fg_residual[:max_imgs * 2, -3:]
                ], dim=0).data.cpu(), '{}/image_obj_{}.jpg'.format(fig_dir, epoch),
                nrow=8, pad_value=1)

            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'iteration': iteration,
                'optimizer_step': optimizer_step,
                **checkpoint_metadata,
            }
            torch.save(checkpoint, os.path.join(save_dir, f'{ds}_ddlp{run_prefix}.pth'))
            torch.save(
                checkpoint,
                os.path.join(
                    save_dir, f'{checkpoint_alias_prefix}_last.pth'
                ),
            )
            animate_trajectory_ddlp(model, config, epoch, device=device, fig_dir=fig_dir,
                                    timestep_horizon=train_animation_horizon,
                                    num_trajetories=1, train=True, cond_steps=cond_steps)
            print("validation step...")
            # Validation ELBO uses timestep_horizon (model's max capacity)
            # Long-range forecasting happens in animate_trajectory_ddlp which uses animation_horizon
            valid_loss = evaluate_validation_elbo_dyn(model, config, epoch, batch_size=batch_size,
                                                      recon_loss_type=recon_loss_type, device=device,
                                                      save_image=True, fig_dir=fig_dir, topk=topk,
                                                      recon_loss_func=recon_loss_func, beta_rec=beta_rec,
                                                      beta_dyn=dynamics_beta_for_epoch(
                                                          epoch, beta_dyn, start_epoch, beta_dyn_ramp_epochs
                                                      ), iou_thresh=iou_thresh,
                                                      timestep_horizon=timestep_horizon,
                                                      animation_horizon=validation_horizon,
                                                      beta_kl=beta_kl, kl_balance=kl_balance, beta_dyn_rec=beta_dyn_rec)
            log_str = f'validation loss: {valid_loss:.3f}\n'
            print(log_str)
            log_line(log_dir, log_str)
            if best_valid_loss > valid_loss:
                log_str = f'validation loss updated: {best_valid_loss:.3f} -> {valid_loss:.3f}\n'
                print(log_str)
                log_line(log_dir, log_str)
                best_valid_loss = valid_loss
                best_valid_epoch = epoch
                checkpoint = {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'iteration': iteration,
                    'optimizer_step': optimizer_step,
                    **checkpoint_metadata,
                }
                torch.save(checkpoint,
                           os.path.join(save_dir,
                                        f'{ds}_ddlp{run_prefix}_best.pth'))
                torch.save(
                    checkpoint,
                    os.path.join(
                        save_dir, f'{checkpoint_alias_prefix}_best.pth'
                    ),
                )
            torch.cuda.empty_cache()
            if eval_im_metrics and epoch > 0:
                # Use validation_horizon for image metrics evaluation.
                valid_imm_results = eval_ddlp_im_metric(model, device, config,
                                                        timestep_horizon=validation_horizon, val_mode='val',
                                                        eval_dir=log_dir,
                                                        cond_steps=validation_cond_steps, batch_size=batch_size)
                log_str = f'validation: lpips: {valid_imm_results["lpips"]:.3f}, '
                log_str += f'psnr: {valid_imm_results["psnr"]:.3f}, ssim: {valid_imm_results["ssim"]:.3f}\n'
                val_lpips = valid_imm_results['lpips']
                print(log_str)
                log_line(log_dir, log_str)
                if (not torch.isinf(torch.tensor(val_lpips))) and (best_val_lpips > val_lpips):
                    log_str = f'validation lpips updated: {best_val_lpips:.3f} -> {val_lpips:.3f}\n'
                    print(log_str)
                    log_line(log_dir, log_str)
                    best_val_lpips = val_lpips
                    best_val_lpips_epoch = epoch
                    checkpoint = {
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'epoch': epoch,
                        'iteration': iteration,
                        'optimizer_step': optimizer_step,
                        **checkpoint_metadata,
                    }
                    torch.save(checkpoint,
                               os.path.join(save_dir, f'{ds}_ddlp{run_prefix}_best_lpips.pth'))
                    torch.save(
                        checkpoint,
                        os.path.join(
                            save_dir,
                            f'{checkpoint_alias_prefix}_best_lpips.pth'
                        ),
                    )
                torch.cuda.empty_cache()
        
        # collect validation losses
        valid_losses.append(valid_loss)
        if eval_im_metrics:
            val_lpipss.append(val_lpips)
       
        # plot graphs
        if epoch > 0:
            num_plots = 4
            fig = plt.figure()
            ax = fig.add_subplot(num_plots, 1, 1)
            ax.plot(np.arange(len(losses[1:])), losses[1:], label="loss")
            ax.set_title(run_name)
            ax.legend()

            ax = fig.add_subplot(num_plots, 1, 2)
            ax.plot(np.arange(len(losses_kl[1:])), losses_kl[1:], label="kl", color='red')
            if learned_feature_dim > 0:
                ax.plot(np.arange(len(losses_kl_kp[1:])), losses_kl_kp[1:], label="kl_kp", color='cyan')
                ax.plot(np.arange(len(losses_kl_feat[1:])), losses_kl_feat[1:], label="kl_feat", color='green')
            ax.legend()

            ax = fig.add_subplot(num_plots, 1, 3)
            ax.plot(np.arange(len(losses_rec[1:])), losses_rec[1:], label="rec", color='green')
            ax.legend()

            ax = fig.add_subplot(num_plots, 1, 4)
            ax.plot(np.arange(len(valid_losses[1:])), valid_losses[1:], label="valid_loss", color='magenta')
            ax.legend()
            plt.tight_layout()
            plt.savefig(f'{fig_dir}/{run_name}_graph.jpg')
            plt.close('all')
    
    final_checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': last_completed_epoch,
        'iteration': iteration,
        'optimizer_step': optimizer_step,
        **checkpoint_metadata,
    }
    torch.save(
        final_checkpoint,
        os.path.join(save_dir, f'{checkpoint_alias_prefix}_last.pth'),
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DDLP Single-GPU Training")
    parser.add_argument("-d", "--dataset", type=str, default='balls',
                        help="dataset of to train the model on: ['traffic', 'clevrer', 'obj3d128', 'phyre']")
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help="Override num_epochs from the JSON configuration.",
    )
    args = parser.parse_args()
    ds = args.dataset
    if ds.endswith('json'):
        conf_path = ds
    else:
        conf_path = os.path.join('./configs', f'{ds}.json')

    train_ddlp(conf_path, num_epochs_override=args.num_epochs)
