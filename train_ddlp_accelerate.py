"""
Main DDLP training function for multi-GPU machines.
We use HuggingFace Accelerate: https://huggingface.co/docs/accelerate/index
Set visible GPUs through `accelerate launch --gpu_ids` or CUDA_VISIBLE_DEVICES.
"""
# imports
import os
import numpy as np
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
    parse_latent_overshooting_horizons,
)
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import torch.optim as optim
# modules
from models import ObjectDynamicsDLP
# datasets
from datasets.get_dataset import get_video_dataset
# util functions
from utils.util_func import plot_keypoints_on_image_batch, prepare_logdir, get_config, \
    save_config, log_line, plot_bb_on_image_batch_from_z_scale_nms, plot_bb_on_image_batch_from_masks_nms
from utils.checkpoint_loading import (
    classify_weights_only_compatibility,
    filter_checkpoint_state_dict_for_weights_only as _filter_checkpoint_state_dict_for_weights_only,
)
from utils.distributed_batch import (
    record_distributed_batch,
    resolve_accumulation_group,
    resolve_distributed_batch,
)
from utils.full_resume import validate_native_full_resume_checkpoint
from utils.stage1_schedule import (
    dynamics_beta_for_epoch,
    offset_scale_for_epoch,
    parse_optional_epoch,
    resolve_stage1_epoch_state,
)
from utils.model_config import (
    object_dynamics_model_kwargs,
    proposal_context_log_message,
)
from utils.interleaved_shooting import (
    shooting_activation_fraction,
    stratified_shooting_batch_mask,
    validate_interleaved_config,
)
from utils.rng_state import capture_rng_state, restore_rng_state
from utils.stage1_training_objective import (
    Stage1TrainingObjective,
    unwrap_stage1_model,
)
from eval.eval_model import evaluate_validation_elbo_dyn, animate_trajectory_ddlp
from eval.eval_gen_metrics import eval_ddlp_im_metric
from accelerate import Accelerator, DistributedDataParallelKwargs

matplotlib.use("Agg")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


_SHOOTING_DIAGNOSTIC_KEYS = (
    'shooting_position_anchor_kl',
    'shooting_attribute_kl',
    'shooting_attribute_kl_scale',
    'shooting_attribute_kl_content',
    'shooting_attribute_kl_background',
    'shooting_prior_frame_rec',
    'shooting_posterior_frame_rec',
    'shooting_dynamic_discount_sum',
    'shooting_anchor_discount_sum',
    'shooting_attribute_discount_sum',
    'shooting_reconstruction_denominator',
    'loss_position_bound',
    'shooting_schedule_active',
    'shooting_grad_posterior',
    'shooting_grad_decoder',
    'shooting_grad_position_prior',
    'shooting_grad_attribute_prior',
)


def _named_gradient_norm(model, prefixes):
    squared = None
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not name.startswith(prefixes):
            continue
        value = parameter.grad.detach().float().square().sum()
        squared = value if squared is None else squared + value
    if squared is None:
        return torch.zeros((), device=next(model.parameters()).device)
    return squared.sqrt()


def _shooting_gradient_norms(model):
    return {
        'shooting_grad_posterior': _named_gradient_norm(
            model,
            (
                'fg_module.particle_attribute_enc.',
                'fg_module.particle_features_enc.',
                'bg_module.bg_cnn_enc.',
                'bg_module.bg_enc.',
            ),
        ),
        'shooting_grad_decoder': _named_gradient_norm(
            model,
            (
                'fg_module.object_dec.',
                'bg_module.latent_to_feat_map.',
                'bg_module.dec.',
            ),
        ),
        'shooting_grad_position_prior': _named_gradient_norm(
            model, ('position_dyn_module.',)
        ),
        'shooting_grad_attribute_prior': _named_gradient_norm(
            model, ('attribute_dyn_module.',)
        ),
    }


def _distributed_mean_values(accelerator, values):
    """Rank-average scalar diagnostics with one collective per batch."""
    keys = list(values)
    local_values = []
    for key in keys:
        value = values[key]
        if not torch.is_tensor(value):
            value = torch.tensor(float(value), device=accelerator.device)
        local_values.append(value.detach().float().mean())
    local = torch.stack(local_values).reshape(1, -1)
    gathered = accelerator.gather(local)
    means = gathered.mean(dim=0).cpu().tolist()
    return dict(zip(keys, means))


def _gather_rng_states(accelerator):
    """Collect each rank's process RNG state at an epoch boundary."""
    local_state = capture_rng_state()
    if accelerator.num_processes == 1:
        return [local_state]
    if not torch.distributed.is_initialized():
        raise RuntimeError("distributed RNG gathering requires a process group")
    states = [None] * accelerator.num_processes
    torch.distributed.all_gather_object(states, local_state)
    return states


def _restore_rank_rng_state(checkpoint, accelerator, *, required):
    states = checkpoint.get('rng_state_by_rank')
    if states is None:
        if required:
            raise ValueError(
                "This distributed resume requires rng_state_by_rank"
            )
        return False
    if len(states) != accelerator.num_processes:
        raise ValueError(
            "checkpoint RNG rank count does not match this launch: "
            f"{len(states)} != {accelerator.num_processes}"
        )
    restore_rng_state(states[accelerator.process_index])
    return True


def _checkpoint_payload(
    model, optimizer, scheduler, *, epoch, iteration, optimizer_step,
    rng_state_by_rank, metadata,
):
    return {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': int(epoch),
        'iteration': int(iteration),
        'optimizer_step': int(optimizer_step),
        'rng_state_by_rank': rng_state_by_rank,
        **metadata,
    }


def build_model_from_config(config):
    """Build ObjectDynamicsDLP from the shared constructor contract."""
    return ObjectDynamicsDLP(**object_dynamics_model_kwargs(config))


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
    dynamics_mode_cfg = str(config.get('dynamics_mode', 'scheduled')).strip().lower()
    find_unused_parameters = (
        interleaved_training
        or config['start_dyn_epoch'] > 0
        or not config['train_enc_prior']
        or dynamics_mode_cfg == 'none'
    )
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=find_unused_parameters)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    # in conf: "num_processes": num_visible_gpus
    hparams = config  # to save a copy of the hyper-parameters
    seed = int(config.get('seed', 0))
    random.seed(seed + accelerator.process_index)
    np.random.seed(seed + accelerator.process_index)
    torch.manual_seed(seed + accelerator.process_index)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + accelerator.process_index)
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
    configured_num_processes = config.get('accelerate_num_processes')
    if (
        configured_num_processes is not None
        and int(configured_num_processes) != accelerator.num_processes
    ):
        raise ValueError(
            "Accelerate process count does not match the experiment config: "
            f"{accelerator.num_processes} != {configured_num_processes}"
        )
    distributed_batch = resolve_distributed_batch(
        config, accelerator.num_processes
    )
    record_distributed_batch(config, distributed_batch)
    batch_size = distributed_batch.per_process
    gradient_accumulation_steps = (
        distributed_batch.gradient_accumulation_steps
    )
    if (
        accelerator.is_main_process
        and config.get('accelerate_preserve_global_batch_size', False)
    ):
        print(
            "distributed batch: "
            f"requested_global={distributed_batch.requested_global}, "
            f"per_process={distributed_batch.per_process}, "
            f"num_processes={distributed_batch.num_processes}, "
            f"gradient_accumulation_steps="
            f"{distributed_batch.gradient_accumulation_steps}, "
            f"effective_global={distributed_batch.effective_global}"
        )
    lr = config['lr']
    num_epochs = config['num_epochs']
    max_train_steps = config.get('max_train_steps')
    if max_train_steps is not None:
        max_train_steps = int(max_train_steps)
        if max_train_steps <= 0:
            raise ValueError("max_train_steps must be positive when provided")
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

    # model
    timestep_horizon = config['timestep_horizon']
    kp_range = config['kp_range']
    kp_activation = config['kp_activation']
    enc_channels = config['enc_channels']
    prior_channels = config['prior_channels']
    pad_mode = config['pad_mode']
    n_kp = config['n_kp']  # kp per patch in prior, best to leave at 1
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
    use_fixed_background = config.get('use_fixed_background', False)
    fixed_bg_value = float(config.get('fixed_bg_value', 1.0))
    learn_fixed_background = bool(config.get('learn_fixed_background', True))
    learn_fixed_RGB_background = bool(config.get('learn_fixed_RGB_background', False))
    sequence_encoder_mode = str(config.get('sequence_encoder_mode', 'legacy')).strip().lower()
    dynamics_mode = str(config.get('dynamics_mode', 'scheduled')).strip().lower()
    deterministic_model = bool(config.get('deterministic_model', False))
    if training_stage not in {
        'native_ddlp', 'stage1', 'sparse_variational_multiple_shooting'
    }:
        raise ValueError(
            "train_ddlp_accelerate.py implements Stage 1 DDLP training. "
            "Use train_prior_rollout.py for Stage 2."
        )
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

    # Optional Route-A latent overshooting. The ordinary reconstruction and
    # one-step dynamics losses still use `timestep_horizon`; the longer window
    # is used only for multi-step position-prior KL targets.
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
    model = build_model_from_config(config)
    if accelerator.is_main_process:
        print(model.info())
        if use_bg_shuffle:
            print(f"background shuffle enabled: prob={bg_shuffle_prob}, start_epoch={bg_shuffle_start_epoch}")
    # prepare saving location
    run_name = f'{ds}_ddlp' + run_prefix
    configured_output_dir = config.get('output_dir')
    if configured_output_dir:
        log_dir = str(Path(configured_output_dir).expanduser().resolve())
        if accelerator.is_main_process:
            os.makedirs(log_dir, exist_ok=True)
            os.makedirs(os.path.join(log_dir, 'figures'), exist_ok=True)
            os.makedirs(os.path.join(log_dir, 'saves'), exist_ok=True)
    else:
        log_dir = prepare_logdir(runname=run_name, src_dir='./outputs', accelerator=accelerator)
    fig_dir = os.path.join(log_dir, 'figures')
    save_dir = os.path.join(log_dir, 'saves')
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_config(log_dir, hparams)

    # prepare loss functions
    if recon_loss_type == "vgg":
        recon_loss_func = VGGDistance(device=accelerator.device)
    else:
        recon_loss_func = calc_reconstruction_loss

    # optimizer and scheduler
    optimizer = optim.Adam(model.get_parameters(), lr=lr, betas=adam_betas, eps=adam_eps, weight_decay=weight_decay)
    if interleaved_training:
        model = Stage1TrainingObjective(model, shooting_config)
    # Accelerate/DDP must wrap the outer objective for iterative shooting.
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=scheduler_gamma, verbose=True)
    train_start_epoch = 0
    resume_iteration = None
    resume_optimizer_step = None

    if load_model and pretrained_path is not None:
        try:
            checkpoint = torch.load(pretrained_path, map_location=accelerator.device)
            unwrapped_model = unwrap_stage1_model(accelerator, model)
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
                        unwrapped_model,
                        ignore_shape_mismatch=ignore_incompatible_checkpoint_shapes,
                        exclude_prefixes=checkpoint_exclude_prefixes,
                    )
                )
                incompatible = unwrapped_model.load_state_dict(
                    state_dict, strict=False
                )
                compatibility = classify_weights_only_compatibility(
                    incompatible,
                    allowed_missing_prefixes=checkpoint_exclude_prefixes,
                )
                if not compatibility.compatible:
                    raise ValueError(
                        "Unexpected checkpoint incompatibility in weights-only mode. "
                        f"missing={compatibility.unexpected_missing_keys}, "
                        f"unexpected={compatibility.unexpected_keys}"
                    )
                if reset_posterior_logvar_on_load:
                    unwrapped_model.reset_position_logvar_outputs()
                train_start_epoch = 0
                resume_iteration = None
                resume_optimizer_step = None
                print("loaded checkpoint weights only; training state was reset")
                print(f"initialized new keys: {incompatible.missing_keys}")
                if skipped_shape_mismatch:
                    print(
                        "skipped shape-mismatched checkpoint tensors: "
                        f"{skipped_shape_mismatch}"
                    )
                if skipped_missing_target:
                    print(
                        "skipped source-only checkpoint tensors: "
                        f"{skipped_missing_target}"
                    )
            else:
                if interleaved_training:
                    required = {
                        'model_state_dict', 'optimizer_state_dict',
                        'scheduler_state_dict', 'epoch', 'iteration',
                        'optimizer_step', 'training_stage',
                        'probabilistic_regime', 'accelerate_num_processes',
                    }
                    missing = sorted(required.difference(checkpoint))
                    if missing:
                        raise ValueError(
                            f"{pretrained_path} is missing resume state: {missing}"
                        )
                    if checkpoint['probabilistic_regime'] != 'interleaved':
                        raise ValueError(
                            "interleaved training requires an interleaved checkpoint"
                        )
                    if checkpoint['training_stage'] != training_stage:
                        raise ValueError(
                            "interleaved checkpoint training stage does not match"
                        )
                    if int(checkpoint['accelerate_num_processes']) != accelerator.num_processes:
                        raise ValueError(
                            "resume must use the checkpoint's original rank count"
                        )
                    checkpoint_epoch = int(checkpoint['epoch'])
                    resume_iteration = int(checkpoint['iteration'])
                    train_start_epoch = checkpoint_epoch + 1
                    resume_optimizer_step = checkpoint.get('optimizer_step')
                else:
                    resume_metadata = validate_native_full_resume_checkpoint(
                        checkpoint,
                        path=pretrained_path,
                    )
                    checkpoint_epoch = resume_metadata['saved_epoch']
                    train_start_epoch = resume_metadata['resume_epoch']
                    resume_iteration = resume_metadata['iteration']
                    resume_optimizer_step = checkpoint.get('optimizer_step')
                unwrapped_model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                restored_rng = _restore_rank_rng_state(
                    checkpoint,
                    accelerator,
                    required=(
                        interleaved_training
                        and bool(config.get('require_rng_state_on_resume', False))
                    ),
                )
                accelerator.print(
                    f"loaded complete checkpoint from epoch {checkpoint_epoch}; "
                    f"iteration={resume_iteration}; "
                    f"rank_rng_restored={restored_rng}"
                )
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
    losses_shooting_num_future_anchors = []
    losses_shooting_num_prior_frames = []
    losses_shooting_num_blocks = []
    shooting_epoch_diagnostics = {
        key: [] for key in _SHOOTING_DIAGNOSTIC_KEYS
    }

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
    iter_per_epoch = (
        len(dataloader) + gradient_accumulation_steps - 1
    ) // gradient_accumulation_steps
    dynamics_warmup_iters = max(warmup_epoch, 1) * max(10_000, iter_per_epoch)
    iter_per_step = dynamics_warmup_iters // timestep_horizon
    max_iterations_per_step = [iter_per_step * (i + 1) for i in range(timestep_horizon)]
    if resume_iteration is not None:
        iteration = resume_iteration
    else:
        resumed_dyn_epochs = max(0, train_start_epoch - start_epoch)
        iteration = resumed_dyn_epochs * iter_per_epoch
    if resume_optimizer_step is not None:
        optimizer_step = int(resume_optimizer_step)
    else:
        optimizer_step = train_start_epoch * iter_per_epoch

    checkpoint_metadata = {
        'training_stage': training_stage,
        'probabilistic_regime': probabilistic_regime,
        'accelerate_num_processes': accelerator.num_processes,
    }
    if interleaved_training:
        checkpoint_metadata['shooting_config'] = dict(shooting_config)
    checkpoint_alias_prefix = (
        'stage1_sparse_ms' if interleaved_training else 'stage1_native'
    )

    if train_start_epoch >= num_epochs:
        accelerator.print(f"checkpoint already reached epoch {train_start_epoch - 1}, "
                          f"which is >= num_epochs-1 ({num_epochs - 1}). nothing to train.")
        accelerator.wait_for_everyone()
        unwrapped_model = unwrap_stage1_model(accelerator, model)
        return unwrapped_model

    if train_start_epoch > 0:
        accelerator.print(f"resuming loop from epoch {train_start_epoch} with iteration={iteration}")

    proposal_freeze_last_active = None
    proposal_context_last_message = None
    optimizer_steps_this_run = 0
    reached_max_train_steps = False
    last_epoch = train_start_epoch - 1
    proposal_context_configured = str(
        config.get('proposal_context_mode', 'none')
    ).strip().lower() not in {'', 'none', 'off', 'false', 'disabled', 'legacy', 'first_frame'}
    for epoch in range(train_start_epoch, num_epochs):
        last_epoch = epoch
        model.train()
        epoch_state = resolve_stage1_epoch_state(
            config,
            epoch,
            sequence_length=timestep_horizon + 1,
        )
        proposal_context_indices = epoch_state.proposal_context_indices
        proposal_context_aggregate = config.get('proposal_context_aggregate', 'pool_nms')
        proposal_context_scale_source = config.get(
            'proposal_context_scale_source', 'selected_context'
        )
        proposal_freeze_active = epoch_state.proposal_freeze_active
        if proposal_freeze_epoch is not None:
            unwrapped_for_freeze = unwrap_stage1_model(accelerator, model)
            freeze_status = unwrapped_for_freeze.set_proposal_freeze(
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
                accelerator.print(msg)
                if accelerator.is_main_process:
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
        batch_losses_shooting_num_future_anchors = []
        batch_losses_shooting_num_prior_frames = []
        batch_losses_shooting_num_blocks = []
        batch_shooting_diagnostics = {
            key: [] for key in _SHOOTING_DIAGNOSTIC_KEYS
        }
        batch_shooting_schedule_groups = {
            'K1': [], 'K2': [], 'L2': [], 'L3': [],
        }
        batch_psnrs = []
        shooting_fraction_epoch = (
            shooting_activation_fraction(shooting_config, epoch)
            if interleaved_training and epoch_state.run_dynamics
            else 0.0
        )
        shooting_batch_mask = stratified_shooting_batch_mask(
            len(dataloader), shooting_fraction_epoch
        )

        optimizer.zero_grad()
        pbar = tqdm(iterable=dataloader, disable=not accelerator.is_local_main_process)
        for batch_index, batch in enumerate(pbar):
            (
                accumulation_group_size,
                is_accumulation_boundary,
            ) = resolve_accumulation_group(
                batch_index,
                len(dataloader),
                gradient_accumulation_steps,
            )
            x_full = batch[0].to(accelerator.device)
            x = x_full[:, :timestep_horizon + 1].contiguous()
            x_prior = x  # the input image to the prior is the same as the posterior
            deterministic_this_epoch = epoch_state.deterministic
            noisy = epoch_state.noisy
            use_tracking_encoder = epoch_state.use_tracking_encoder
            offset_scale = epoch_state.offset_scale

            if proposal_context_configured:
                proposal_context_message = proposal_context_log_message(
                    config,
                    epoch,
                    sequence_length=timestep_horizon + 1,
                    use_tracking_encoder=use_tracking_encoder,
                )
                if proposal_context_message != proposal_context_last_message:
                    accelerator.print(proposal_context_message)
                    if accelerator.is_main_process:
                        log_line(log_dir, proposal_context_message + "\n")
                    proposal_context_last_message = proposal_context_message

            run_dynamics = epoch_state.run_dynamics
            beta_dyn_epoch = epoch_state.beta_dyn

            if interleaved_training:
                # Branch choices must be identical on every DDP rank.
                bg_draw = random.Random(
                    seed + epoch * 1_000_003 + batch_index + 97_409
                ).random()
            else:
                bg_draw = np.random.rand()
            apply_bg_shuffle = (
                use_bg_shuffle and
                (not use_sequence_shared_bg) and
                epoch >= bg_shuffle_start_epoch and
                bg_draw < bg_shuffle_prob
            )
            unwrapped_model = unwrap_stage1_model(accelerator, model)
            if run_dynamics:
                discount = iteration / torch.tensor(
                    max_iterations_per_step, device=x.device
                )
                discount = discount.clamp(0.0, 1.0)
                if is_accumulation_boundary:
                    iteration += 1
            else:
                discount = torch.zeros(
                    size=(timestep_horizon,), device=x.device
                )

            if interleaved_training and run_dynamics:
                x = x_full[:, :train_sequence_length].contiguous()
                x_prior = x
                shooting_schedule_seed = (
                    int(shooting_config.get('shooting_schedule_seed', seed))
                    + epoch * 1_000_003
                    + batch_index
                )
                model_output, all_losses = model(
                    objective_mode='interleaved',
                    video=x,
                    deterministic=deterministic_this_epoch,
                    warmup=epoch_state.warmup_active,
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
                    schedule_seed=shooting_schedule_seed,
                    shooting_active=shooting_batch_mask[batch_index],
                    dynamic_discount=discount,
                    proposal_context_indices=proposal_context_indices,
                    proposal_context_aggregate=proposal_context_aggregate,
                    proposal_context_scale_source=proposal_context_scale_source,
                )
            else:
                model_output = model(
                    x,
                    x_prior=x_prior,
                    deterministic=deterministic_this_epoch,
                    warmup=epoch_state.warmup_active,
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
                    proposal_context_scale_source=proposal_context_scale_source,
                )
                if run_dynamics:
                    all_losses = unwrapped_model.calc_elbo(
                        x, model_output, warmup=epoch_state.warmup_active,
                        beta_kl=beta_kl, beta_dyn=beta_dyn_epoch,
                        beta_rec=beta_rec, kl_balance=kl_balance,
                        dynamic_discount=discount,
                        recon_loss_type=recon_loss_type,
                        recon_loss_func=recon_loss_func,
                        beta_dyn_rec=beta_dyn_rec,
                        num_static=num_static_frames,
                        noisy=noisy,
                    )
                else:
                    all_losses = unwrapped_model.calc_elbo_static(
                        x, model_output, warmup=epoch_state.warmup_active,
                        beta_kl=beta_kl, beta_dyn=beta_dyn,
                        beta_rec=beta_rec, kl_balance=kl_balance,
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
                latent_overshooting_weight = (
                    epoch_state.latent_overshooting_weight
                )
                if latent_overshooting_weight > 0.0:
                    extended_output = model(
                        x_full,
                        x_prior=x_full,
                        deterministic=deterministic_this_epoch,
                        warmup=epoch_state.warmup_active,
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
                        unwrapped_model,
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
            accelerator.backward(loss / accumulation_group_size)
            if (
                interleaved_training
                and run_dynamics
                and int(shooting_config.get('shooting_objective_version', 1)) == 2
            ):
                all_losses.update(_shooting_gradient_norms(unwrapped_model))
            if is_accumulation_boundary:
                # torch.nn.utils.clip_grad_norm_(model.module.fg_module.prior.parameters(), 0.1)
                optimizer.step()
                optimizer.zero_grad()
                optimizer_steps_this_run += 1
                optimizer_step += 1
                reached_max_train_steps = (
                    max_train_steps is not None
                    and optimizer_steps_this_run >= max_train_steps
                )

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
            metric_tensors = {
                'psnr': psnr,
                'loss': loss,
                'loss_rec': loss_rec,
                'kl': loss_kl,
                'loss_kl_kp': loss_kl_kp,
                'loss_kl_feat': loss_kl_feat,
                'kl_dyn': loss_kl_dyn,
                'loss_kl_scale': loss_kl_scale,
                'loss_kl_depth': loss_kl_depth,
                'loss_kl_obj_on': loss_kl_obj_on,
                'latent_overshooting_kl': loss_latent_overshooting,
                'latent_overshooting_weight': (
                    latent_overshooting_weight_tensor
                ),
            }
            if interleaved_training and run_dynamics:
                metric_tensors.update(
                    {
                        'shooting_anchor_kl': all_losses['shooting_anchor_kl'],
                        'shooting_anchor_displacement': (
                            all_losses['shooting_anchor_displacement']
                        ),
                        'shooting_num_future_anchors': (
                            all_losses['shooting_num_future_anchors']
                        ),
                        'shooting_num_prior_frames': (
                            all_losses['shooting_num_prior_frames']
                        ),
                        'shooting_num_blocks': all_losses.get(
                            'shooting_num_blocks',
                            torch.zeros((), device=x.device, dtype=loss.dtype),
                        ),
                    }
                )
                metric_tensors.update(
                    {
                        key: all_losses[key]
                        for key in _SHOOTING_DIAGNOSTIC_KEYS
                        if key in all_losses
                    }
                )
            metrics = _distributed_mean_values(accelerator, metric_tensors)
            batch_psnrs.append(metrics['psnr'])
            batch_losses.append(metrics['loss'])
            batch_losses_rec.append(metrics['loss_rec'])
            batch_losses_kl.append(metrics['kl'])
            batch_losses_kl_kp.append(metrics['loss_kl_kp'])
            batch_losses_kl_feat.append(metrics['loss_kl_feat'])
            batch_losses_kl_dyn.append(metrics['kl_dyn'])
            batch_losses_kl_scale.append(metrics['loss_kl_scale'])
            batch_losses_kl_depth.append(metrics['loss_kl_depth'])
            batch_losses_kl_obj_on.append(metrics['loss_kl_obj_on'])
            batch_losses_latent_overshooting.append(
                metrics['latent_overshooting_kl']
            )
            batch_losses_latent_overshooting_weight.append(
                metrics['latent_overshooting_weight']
            )
            if interleaved_training and run_dynamics:
                batch_losses_shooting_anchor_kl.append(
                    metrics['shooting_anchor_kl']
                )
                batch_losses_shooting_anchor_displacement.append(
                    metrics['shooting_anchor_displacement']
                )
                batch_losses_shooting_num_future_anchors.append(
                    metrics['shooting_num_future_anchors']
                )
                batch_losses_shooting_num_prior_frames.append(
                    metrics['shooting_num_prior_frames']
                )
                batch_losses_shooting_num_blocks.append(
                    metrics['shooting_num_blocks']
                )
                for key in _SHOOTING_DIAGNOSTIC_KEYS:
                    if key in metrics:
                        batch_shooting_diagnostics[key].append(metrics[key])
                if bool(model_output.get('shooting_schedule_active', False)):
                    blocks = model_output.get('shooting_blocks', [])
                    block_count_key = f'K{len(blocks)}'
                    if block_count_key in batch_shooting_schedule_groups:
                        batch_shooting_schedule_groups[
                            block_count_key
                        ].append(metrics['loss'])
                    for block_length in {length for _, length in blocks}:
                        length_key = f'L{block_length}'
                        if length_key in batch_shooting_schedule_groups:
                            batch_shooting_schedule_groups[length_key].append(
                                metrics['loss']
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

            if reached_max_train_steps:
                break

            # break  # for debug
        pbar.close()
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
            if batch_losses_shooting_anchor_kl else 0.0
        )
        losses_shooting_anchor_displacement.append(
            np.mean(batch_losses_shooting_anchor_displacement)
            if batch_losses_shooting_anchor_displacement else 0.0
        )
        losses_shooting_num_future_anchors.append(
            np.mean(batch_losses_shooting_num_future_anchors)
            if batch_losses_shooting_num_future_anchors else 0.0
        )
        losses_shooting_num_prior_frames.append(
            np.mean(batch_losses_shooting_num_prior_frames)
            if batch_losses_shooting_num_prior_frames else 0.0
        )
        losses_shooting_num_blocks.append(
            np.mean(batch_losses_shooting_num_blocks)
            if batch_losses_shooting_num_blocks else 0.0
        )
        for key in _SHOOTING_DIAGNOSTIC_KEYS:
            values = batch_shooting_diagnostics[key]
            shooting_epoch_diagnostics[key].append(
                float(np.mean(values)) if values else 0.0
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
        log_str += f'beta_dyn_effective: {beta_dyn_epoch:.6f}\n'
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
            diag = {
                key: shooting_epoch_diagnostics[key][-1]
                for key in _SHOOTING_DIAGNOSTIC_KEYS
            }
            active_count = int(round(sum(
                batch_shooting_diagnostics['shooting_schedule_active']
            )))
            empty_count = (
                len(batch_shooting_diagnostics['shooting_schedule_active'])
                - active_count
            )
            grouped = {
                key: (float(np.mean(values)) if values else float('nan'))
                for key, values in batch_shooting_schedule_groups.items()
            }
            log_str += (
                'shooting anchor KL/displacement: '
                f'{losses_shooting_anchor_kl[-1]:.3f} / '
                f'{losses_shooting_anchor_displacement[-1]:.3f}, '
                f'prior frames: {losses_shooting_num_prior_frames[-1]:.2f}, '
                f'future anchors: {losses_shooting_num_future_anchors[-1]:.2f}, '
                f'blocks: {losses_shooting_num_blocks[-1]:.2f}, '
                f'optimizer_step: {optimizer_step}\n'
                'shooting v2 rec prior/posterior: '
                f'{diag["shooting_prior_frame_rec"]:.3f} / '
                f'{diag["shooting_posterior_frame_rec"]:.3f}, '
                'KL position/attributes: '
                f'{diag["shooting_position_anchor_kl"]:.3f} / '
                f'{diag["shooting_attribute_kl"]:.3f}, '
                f'position bound: {diag["loss_position_bound"]:.6f}\n'
                'shooting v2 active/discount sums/rec denominator: '
                f'{diag["shooting_schedule_active"]:.3f} / '
                f'{diag["shooting_dynamic_discount_sum"]:.3f} / '
                f'{diag["shooting_anchor_discount_sum"]:.3f} / '
                f'{diag["shooting_attribute_discount_sum"]:.3f} / '
                f'{diag["shooting_reconstruction_denominator"]:.1f}\n'
                'shooting v2 gradients posterior/decoder/position/attribute: '
                f'{diag["shooting_grad_posterior"]:.3f} / '
                f'{diag["shooting_grad_decoder"]:.3f} / '
                f'{diag["shooting_grad_position_prior"]:.3f} / '
                f'{diag["shooting_grad_attribute_prior"]:.3f}\n'
                f'shooting v2 executed shooting/empty batches: '
                f'{active_count} / {empty_count}; loss K1/K2/L2/L3: '
                f'{grouped["K1"]:.3f} / {grouped["K2"]:.3f} / '
                f'{grouped["L2"]:.3f} / {grouped["L3"]:.3f}\n'
            )
        if proposal_freeze_epoch is not None:
            log_str += (
                f'proposal_freeze: active={proposal_freeze_active}, '
                f'target={proposal_freeze_target}, '
                f'epoch={proposal_freeze_epoch}\n'
            )
        # log_str += f'mu max: {mu.max()}, mu min: {mu.min()}\n'
        log_str += f'mu max: {mu_tot.max()}, mu min: {mu_tot.min()}\n'
        log_str += f'mu offset max: {mu_offset.max()}, mu offset min: {mu_offset.min()}\n'
        log_str += f'offset scale: {offset_scale:.3f}\n'
        log_str += f'val loss (freq: {eval_epoch_freq}): {valid_loss:.3f},' \
                   f' best: {best_valid_loss:.3f} @ epoch: {best_valid_epoch}\n'
        if obj_on is not None:
            log_str += f'obj_on max: {obj_on.max()}, obj_on min: {obj_on.min()}\n'
            unwrapped_model = unwrap_stage1_model(accelerator, model)
            scale_norm = unwrapped_model.fg_module._scale_logits_to_norm(mu_scale)
            scale_decode_norm = unwrapped_model.fg_module._scale_logits_to_norm(z_scale_decode)
            log_str += f'scale max: {scale_norm.max()}, scale min: {scale_norm.min()}\n'
            log_str += f'decode scale max: {scale_decode_norm.max()}, decode scale min: {scale_decode_norm.min()}\n'
            if z_scale_static is not None:
                scale_static_norm = unwrapped_model.fg_module._scale_logits_to_norm(z_scale_static)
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

        if len(psnrs) > 0:
            log_str += f'mean psnr: {psnrs[-1]:.3f}\n'
        accelerator.print(log_str)
        if accelerator.is_main_process:
            log_line(log_dir, log_str)
        # wait an unwrap model
        accelerator.wait_for_everyone()
        unwrapped_model = unwrap_stage1_model(accelerator, model)

        if reached_max_train_steps:
            accelerator.print(
                "reached max_train_steps="
                f"{max_train_steps}; skipping epoch validation and stopping"
            )
            break

        if epoch % eval_epoch_freq == 0 or epoch == num_epochs - 1:
            if accelerator.is_main_process:
                mu_plot = mu_tot.clamp(min=kp_range[0], max=kp_range[1])
                max_imgs = 8
                img_with_kp = plot_keypoints_on_image_batch(mu_plot, x,
                                                            radius=3, thickness=1, max_imgs=max_imgs, kp_range=kp_range)
                img_with_kp_p = plot_keypoints_on_image_batch(mu_p, x_prior, radius=3, thickness=1, max_imgs=max_imgs,
                                                              kp_range=kp_range)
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
                kp_batch = mu_plot
                scale_batch = unwrapped_model.fg_module._scale_logits_to_norm(z_scale_decode)
                img_with_masks_nms, nms_ind = plot_bb_on_image_batch_from_z_scale_nms(kp_batch, scale_batch, x,
                                                                                      scores=bb_scores,
                                                                                      iou_thresh=iou_thresh,
                                                                                      thickness=1,
                                                                                      max_imgs=max_imgs,
                                                                                      hard_thresh=hard_threshold,
                                                                                      scale_normalized=True)
                alpha_masks = torch.where(alpha_masks < 0.05, 0.0, 1.0)
                img_with_masks_alpha_nms, _ = plot_bb_on_image_batch_from_masks_nms(alpha_masks, x,
                                                                                    scores=bb_scores,
                                                                                    iou_thresh=iou_thresh,
                                                                                    thickness=1,
                                                                                    max_imgs=max_imgs,
                                                                                    hard_thresh=hard_threshold)
                # hard_thresh: a general threshold for bb scores (set None to not use it)
                bb_str = f'bb scores: max: {bb_scores.max():.2f}, min: {bb_scores.min():.2f},' \
                         f' mean: {bb_scores.mean():.2f}\n'
                accelerator.print(bb_str)
                log_line(log_dir, bb_str)
                img_with_kp_topk = plot_keypoints_on_image_batch(topk_kp.clamp(min=kp_range[0], max=kp_range[1]), x,
                                                                 radius=3, thickness=1, max_imgs=max_imgs,
                                                                 kp_range=kp_range)

                dec_objects = model_output['dec_objects']
                bg = model_output['bg']
                vutils.save_image(torch.cat([x[:max_imgs, -3:], img_with_kp[:max_imgs, -3:].to(accelerator.device),
                                             rec_x[:max_imgs, -3:],
                                             img_with_kp_p[:max_imgs, -3:].to(accelerator.device),
                                             img_with_kp_topk[:max_imgs, -3:].to(accelerator.device),
                                             dec_objects[:max_imgs, -3:],
                                             img_with_masks_nms[:max_imgs, -3:].to(accelerator.device),
                                             img_with_masks_alpha_nms[:max_imgs, -3:].to(accelerator.device),
                                             bg[:max_imgs, -3:]],
                                            dim=0).data.cpu(), '{}/image_{}.jpg'.format(fig_dir, epoch),
                                  nrow=8, pad_value=1)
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
            if epoch >= start_epoch:
                animate_trajectory_ddlp(unwrapped_model, config, epoch, device=accelerator.device, fig_dir=fig_dir,
                                        timestep_horizon=train_animation_horizon, num_trajetories=1,
                                        accelerator=accelerator, train=True, cond_steps=cond_steps)
            else:
                accelerator.print(f"skipping trajectory animations until start_dyn_epoch={start_epoch}")
            eval_model = unwrapped_model
            accelerator.print("validation step...")
            # Validation ELBO uses timestep_horizon (model's max capacity).
            # Long-range forecasting happens in animate/eval image metrics.
            valid_loss = evaluate_validation_elbo_dyn(eval_model, config, epoch, batch_size=batch_size,
                                                      recon_loss_type=recon_loss_type, device=accelerator.device,
                                                      save_image=True, fig_dir=fig_dir, topk=topk,
                                                      recon_loss_func=recon_loss_func, beta_rec=beta_rec,
                                                      beta_dyn=beta_dyn_epoch, iou_thresh=iou_thresh,
                                                      timestep_horizon=timestep_horizon,
                                                      animation_horizon=validation_horizon,
                                                      beta_dyn_rec=beta_dyn_rec, beta_kl=beta_kl,
                                                      kl_balance=kl_balance, accelerator=accelerator)
            log_str = f'validation loss: {valid_loss:.3f}\n'
            accelerator.print(log_str)
            if accelerator.is_main_process:
                log_line(log_dir, log_str)
            if best_valid_loss > valid_loss:
                log_str = f'validation loss updated: {best_valid_loss:.3f} -> {valid_loss:.3f}\n'
                accelerator.print(log_str)
                if accelerator.is_main_process:
                    log_line(log_dir, log_str)
                best_valid_loss = valid_loss
                best_valid_epoch = epoch
                best_rng_states = _gather_rng_states(accelerator)
                checkpoint = _checkpoint_payload(
                    unwrapped_model,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    iteration=iteration,
                    optimizer_step=optimizer_step,
                    rng_state_by_rank=best_rng_states,
                    metadata=checkpoint_metadata,
                )
                accelerator.save(
                    checkpoint,
                    os.path.join(save_dir, f'{ds}_ddlp{run_prefix}_best.pth'),
                )
                accelerator.save(
                    checkpoint,
                    os.path.join(
                        save_dir, f'{checkpoint_alias_prefix}_best.pth'
                    ),
                )
            torch.cuda.empty_cache()
            if eval_im_metrics and epoch > 0 and epoch >= start_epoch:
                if accelerator.is_main_process:
                    valid_imm_results = eval_ddlp_im_metric(
                        unwrapped_model,
                        accelerator.device,
                        config,
                        timestep_horizon=validation_horizon,
                        val_mode='val',
                        eval_dir=log_dir,
                        cond_steps=validation_cond_steps,
                        batch_size=batch_size,
                    )
                    val_lpips = float(valid_imm_results['lpips'])
                    log_str = (
                        f'validation: lpips: {val_lpips:.3f}, '
                        f'psnr: {valid_imm_results["psnr"]:.3f}, '
                        f'ssim: {valid_imm_results["ssim"]:.3f}\n'
                    )
                    accelerator.print(log_str)
                    log_line(log_dir, log_str)
                lpips_tensor = torch.tensor(
                    val_lpips if accelerator.is_main_process else float('inf'),
                    device=accelerator.device,
                )
                if accelerator.num_processes > 1:
                    torch.distributed.broadcast(lpips_tensor, src=0)
                val_lpips = float(lpips_tensor.cpu().item())
                if torch.isfinite(lpips_tensor) and best_val_lpips > val_lpips:
                    previous_best = best_val_lpips
                    best_val_lpips = val_lpips
                    best_val_lpips_epoch = epoch
                    best_lpips_rng_states = _gather_rng_states(accelerator)
                    if accelerator.is_main_process:
                        log_str = (
                            f'validation lpips updated: {previous_best:.3f} '
                            f'-> {val_lpips:.3f}\n'
                        )
                        accelerator.print(log_str)
                        log_line(log_dir, log_str)
                        checkpoint = _checkpoint_payload(
                            unwrapped_model,
                            optimizer,
                            scheduler,
                            epoch=epoch,
                            iteration=iteration,
                            optimizer_step=optimizer_step,
                            rng_state_by_rank=best_lpips_rng_states,
                            metadata=checkpoint_metadata,
                        )
                        accelerator.save(
                            checkpoint,
                            os.path.join(
                                save_dir,
                                f'{ds}_ddlp{run_prefix}_best_lpips.pth',
                            ),
                        )
                        accelerator.save(
                            checkpoint,
                            os.path.join(
                                save_dir,
                                f'{checkpoint_alias_prefix}_best_lpips.pth',
                            ),
                        )
                torch.cuda.empty_cache()
        valid_losses.append(valid_loss)
        if eval_im_metrics:
            val_lpipss.append(val_lpips)
        # plot graphs
        if epoch > 0 and accelerator.is_main_process:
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

        # Save the rolling checkpoint after validation/metrics so each rank's
        # restored RNG state matches the start of the next training epoch.
        accelerator.wait_for_everyone()
        epoch_rng_states = _gather_rng_states(accelerator)
        if accelerator.is_main_process:
            checkpoint = _checkpoint_payload(
                unwrapped_model,
                optimizer,
                scheduler,
                epoch=epoch,
                iteration=iteration,
                optimizer_step=optimizer_step,
                rng_state_by_rank=epoch_rng_states,
                metadata=checkpoint_metadata,
            )
            accelerator.save(
                checkpoint,
                os.path.join(save_dir, f'{ds}_ddlp{run_prefix}.pth'),
            )
            accelerator.save(
                checkpoint,
                os.path.join(
                    save_dir, f'{checkpoint_alias_prefix}_last.pth'
                ),
            )

    accelerator.wait_for_everyone()
    unwrapped_model = unwrap_stage1_model(accelerator, model)
    final_rng_states = _gather_rng_states(accelerator)
    if accelerator.is_main_process:
        final_checkpoint = _checkpoint_payload(
            unwrapped_model,
            optimizer,
            scheduler,
            epoch=last_epoch,
            iteration=iteration,
            optimizer_step=optimizer_step,
            rng_state_by_rank=final_rng_states,
            metadata=checkpoint_metadata,
        )
        accelerator.save(
            final_checkpoint,
            os.path.join(
                save_dir, f'{checkpoint_alias_prefix}_last.pth'
            ),
        )
    accelerator.wait_for_everyone()
    return unwrapped_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DDLP Multi-GPU Training")
    parser.add_argument("-d", "--dataset", type=str, default='balls',
                        help="dataset of to train the model on: ['balls', 'traffic', 'clevrer', 'obj3d', 'phyre]")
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
