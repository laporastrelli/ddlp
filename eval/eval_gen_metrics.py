"""
Evaluate image metrics such as LPIPS, PSNR and SSIM using PIQA,
"""

# set workdir
import os
import sys

sys.path.append(os.getcwd())
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
import argparse
import json
from tqdm import tqdm
from models import ObjectDynamicsDLP
from utils.finite_tracking import NonFiniteTrackingError
from utils.model_config import stage6_position_model_kwargs
# datasets
from datasets.get_dataset import get_video_dataset, get_image_dataset

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from piqa import PSNR, LPIPS, SSIM
except ImportError:
    print("piqa library required to compute image metrics")
    raise SystemExit


class ImageMetrics(nn.Module):
    """
    A class to calculate visual metrics between generated and ground-truth images
    """

    def __init__(self, metrics=('ssim', 'psnr', 'lpips')):
        super().__init__()
        self.metrics = metrics
        self.ssim = SSIM(reduction='none') if 'ssim' in self.metrics else None
        self.psnr = PSNR(reduction='none') if 'psnr' in self.metrics else None
        self.lpips = LPIPS(network='vgg', reduction='none') if 'lpips' in self.metrics else None

    @torch.no_grad()
    def forward(self, x, y):
        # x, y: [batch_size, 3, im_size, im_size] in [0,1]
        results = {}
        if self.ssim is not None:
            results['ssim'] = self.ssim(x, y)
        if self.psnr is not None:
            results['psnr'] = self.psnr(x, y)
        if self.lpips is not None:
            results['lpips'] = self.lpips(x, y)
        return results


def _evaluate_frame_chunks(evaluator, x, y, chunk_size):
    """Evaluate frame metrics without materializing all VGG features at once."""
    if chunk_size <= 0:
        raise ValueError("image metric chunk size must be positive")
    chunk_results = {}
    for start in range(0, x.shape[0], chunk_size):
        end = min(start + chunk_size, x.shape[0])
        result = evaluator(x[start:end], y[start:end])
        for name, values in result.items():
            chunk_results.setdefault(name, []).append(
                values.detach().cpu()
            )
    return {
        name: torch.cat(values, dim=0)
        for name, values in chunk_results.items()
    }

def _sample_valid_auxiliary_trajectories(
    model,
    x,
    *,
    cond_steps,
    num_steps,
    sequence_indices,
):
    """Sample a metric batch, isolating and skipping invalid videos."""
    sample_kwargs = {
        "cond_steps": cond_steps,
        "num_steps": num_steps,
    }
    try:
        generated = model.sample(
            x,
            sequence_indices=sequence_indices,
            **sample_kwargs,
        )
    except NonFiniteTrackingError as batch_error:
        print(
            "[aux-metrics] invalid tracking state in batch; retrying each "
            f"trajectory separately: {batch_error}"
        )
        valid_inputs = []
        valid_generated = []
        skipped = []
        for local_index, video_index in enumerate(sequence_indices):
            try:
                generated_one = model.sample(
                    x[local_index:local_index + 1],
                    sequence_indices=[video_index],
                    **sample_kwargs,
                )
            except NonFiniteTrackingError as trajectory_error:
                reason = str(trajectory_error)
                print(
                    f"[aux-metrics] skipping video_index={video_index}: "
                    f"{reason}"
                )
                skipped.append({
                    "video_index": int(video_index),
                    "reason": reason,
                })
                continue
            if not bool(torch.isfinite(generated_one).all()):
                reason = "generated trajectory contains non-finite values"
                print(
                    f"[aux-metrics] skipping video_index={video_index}: "
                    f"{reason}"
                )
                skipped.append({
                    "video_index": int(video_index),
                    "reason": reason,
                })
                continue
            valid_inputs.append(x[local_index:local_index + 1])
            valid_generated.append(generated_one)
        if not valid_inputs:
            return x[:0], None, skipped
        return (
            torch.cat(valid_inputs, dim=0),
            torch.cat(valid_generated, dim=0),
            skipped,
        )

    input_finite = torch.isfinite(x).reshape(x.shape[0], -1).all(dim=1)
    generated_finite = torch.isfinite(generated).reshape(
        generated.shape[0], -1
    ).all(dim=1)
    valid_mask = input_finite & generated_finite
    skipped = []
    for local_index in (~valid_mask).nonzero(
        as_tuple=False
    ).detach().cpu().flatten().tolist():
        video_index = int(sequence_indices[local_index])
        reason = (
            "input trajectory contains non-finite values"
            if not bool(input_finite[local_index])
            else "generated trajectory contains non-finite values"
        )
        print(
            f"[aux-metrics] skipping video_index={video_index}: {reason}"
        )
        skipped.append({
            "video_index": video_index,
            "reason": reason,
        })
    return x[valid_mask], generated[valid_mask], skipped

def eval_ddlp_im_metric(model, device, config, timestep_horizon=50, val_mode='val', eval_dir='./',
                        cond_steps=10,
                        metrics=('ssim', 'psnr', 'lpips'), batch_size=32,
                        metric_batch_size=None, verbose=False,
                        accelerator=None):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    root = config['root']  # dataset root
    dataset = get_video_dataset(
        ds,
        root,
        seq_len=timestep_horizon,
        mode=val_mode,
        image_size=image_size,
        dataset_kwargs=config.get('dataset_kwargs'),
    )

    dataloader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=0, drop_last=False)
    model_timestep_horizon = model.timestep_horizon
    cond_steps = model_timestep_horizon if cond_steps is None else cond_steps
    metric_batch_size = int(
        metric_batch_size
        if metric_batch_size is not None
        else config.get("image_metric_batch_size", 32)
    )
    if metric_batch_size <= 0:
        raise ValueError("image_metric_batch_size must be positive")

    # image metric instance
    evaluator = ImageMetrics(metrics=metrics).to(device)

    results = {}
    ssims = []
    psnrs = []
    lpipss = []
    skipped_trajectories = []
    valid_trajectories = 0
    for i, batch in enumerate(tqdm(dataloader)):
        x = batch[0][:, :timestep_horizon].to(device)
        sequence_indices = list(range(
            i * batch_size,
            i * batch_size + x.shape[0],
        ))
        with torch.no_grad():
            x, generated, skipped = _sample_valid_auxiliary_trajectories(
                model,
                x,
                cond_steps=cond_steps,
                num_steps=timestep_horizon - cond_steps,
                sequence_indices=sequence_indices,
            )
            skipped_trajectories.extend(skipped)
            if generated is None:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            valid_trajectories += int(x.shape[0])
            generated = generated.clamp(0, 1)
            assert x.shape[1] == generated.shape[1], "prediction and gt frames shape don't match"
            target_frames = x[:, cond_steps:].reshape(
                -1, *x.shape[2:]
            )
            generated_frames = generated[:, cond_steps:].reshape(
                -1, *generated.shape[2:]
            )
            results = _evaluate_frame_chunks(
                evaluator,
                target_frames,
                generated_frames,
                metric_batch_size,
            )
        # [batch_size * T]
        if 'ssim' in metrics:
            ssims.append(results['ssim'])
        if 'psnr' in metrics:
            psnrs.append(results['psnr'])
        if 'lpips' in metrics:
            lpipss.append(results['lpips'])
        del generated, target_frames, generated_frames
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metric_values = {
        "ssim": ssims,
        "psnr": psnrs,
        "lpips": lpipss,
    }
    for metric_name in metrics:
        values = metric_values[metric_name]
        if values:
            values = torch.cat(values, dim=0)
            results[metric_name] = values.mean().data.cpu().item()
            results[f"{metric_name}_std"] = values.std().data.cpu().item()
        else:
            results[metric_name] = float("nan")
            results[f"{metric_name}_std"] = float("nan")

    results["num_valid_trajectories"] = valid_trajectories
    results["num_skipped_trajectories"] = len(skipped_trajectories)
    results["skipped_trajectories"] = skipped_trajectories
    if skipped_trajectories:
        print(
            "[aux-metrics] completed after skipping "
            f"{len(skipped_trajectories)} invalid trajectories; "
            f"evaluated {valid_trajectories}"
        )

    # save results
    path_to_conf = os.path.join(eval_dir, 'last_val_image_metrics.json')
    with open(path_to_conf, "w") as outfile:
        json.dump(results, outfile, indent=2)

    del evaluator  # clear memory

    return results


def eval_dlp_im_metric(model, device, config, val_mode='val', eval_dir='./',
                       metrics=('ssim', 'psnr', 'lpips'), batch_size=32, verbose=False, accelerator=None):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()
    ds = config['ds']
    ch = config['ch']  # image channels
    image_size = config['image_size']
    root = config['root']  # dataset root
    use_tracking = config['use_tracking']
    dataset = get_image_dataset(ds, root, mode=val_mode, image_size=image_size)

    dataloader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=0, drop_last=False)

    # image metric instance
    evaluator = ImageMetrics(metrics=metrics).to(device)

    results = {}
    ssims = []
    psnrs = []
    lpipss = []
    for i, batch in enumerate(tqdm(dataloader)):
        x = batch[0].to(device)
        if len(x.shape) == 5 and not use_tracking:
            # [bs, T, ch, h, w]
            x = x.view(-1, *x.shape[2:])
        elif len(x.shape) == 4 and use_tracking:
            # [bs, ch, h, w]
            x = x.unsqueeze(1)
        x_prior = x
        with torch.no_grad():
            output = model(x, x_prior=x_prior, deterministic=True)
            generated = output['rec'].clamp(0, 1)
            if len(x.shape) == 5:
                # [bs, T, ch, h, w]
                x = x.view(-1, *x.shape[2:])
            results = evaluator(x, generated)
        # [batch_size * T]
        if 'ssim' in metrics:
            ssims.append(results['ssim'])
        if 'psnr' in metrics:
            psnrs.append(results['psnr'])
        if 'lpips' in metrics:
            lpipss.append(results['lpips'])

    if 'ssim' in metrics:
        ssims = torch.cat(ssims, dim=0)
        mean_ssim = ssims.mean().data.cpu().item()
        std_ssim = ssims.std().data.cpu().item()
        results['ssim'] = mean_ssim
        results['ssim_std'] = std_ssim
    if 'psnr' in metrics:
        psnrs = torch.cat(psnrs, dim=0)
        mean_psnr = psnrs.mean().data.cpu().item()
        std_psnr = psnrs.std().data.cpu().item()
        results['psnr'] = mean_psnr
        results['psnr_std'] = std_psnr
    if 'lpips' in metrics:
        lpipss = torch.cat(lpipss, dim=0)
        mean_lpips = lpipss.mean().data.cpu().item()
        std_lpips = lpipss.std().data.cpu().item()
        results['lpips'] = mean_lpips
        results['lpips_std'] = std_lpips

    # save results
    path_to_conf = os.path.join(eval_dir, 'last_val_image_metrics.json')
    with open(path_to_conf, "w") as outfile:
        json.dump(results, outfile, indent=2)

    del evaluator  # clear memory

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DDLP Video Prediction Evaluation")
    parser.add_argument("-d", "--dataset", type=str, default='balls',
                        help="dataset to use: ['balls', 'traffic', 'clevrer', 'obj3d128', ...]")
    parser.add_argument("-p", "--path", type=str,
                        help="path to model directory, e.g. ./310822_141959_balls_ddlp")
    parser.add_argument("--checkpoint", type=str,
                        help="direct path to model checkpoint, e.g. ./checkpoints/ddlp-obj3d128/obj3d_ddlp.pth",
                        default="")
    parser.add_argument("--use_last", action='store_true',
                        help="use the last checkpoint instead of best")
    parser.add_argument("--use_train", action='store_true',
                        help="use the train set for the predictions")
    parser.add_argument("--sample", action='store_true',
                        help="use stochastic (non-deterministic) predictions")
    parser.add_argument("--cpu", action='store_true',
                        help="use cpu for inference")
    parser.add_argument("-c", "--cond_steps", type=int, help="the initial number of frames for predictions", default=-1)
    parser.add_argument("-b", "--batch_size", type=int, help="batch size", default=10)
    parser.add_argument("--horizon", type=int, help="timestep horizon for prediction", default=50)
    parser.add_argument("--prefix", type=str, default='',
                        help="prefix used for model saving")
    args = parser.parse_args()
    # parse input
    dir_path = args.path
    checkpoint_path = args.checkpoint
    ds = args.dataset
    use_train = args.use_train
    cond_steps = args.cond_steps
    timestep_horizon = args.horizon
    batch_size = args.batch_size
    use_cpu = args.cpu
    deterministic = not args.sample
    prefix = args.prefix
    # load model config
    model_ckpt_name = f'{ds}_ddlp{prefix}.pth'
    # model_best_ckpt_name = f'{ds}_ddlp{prefix}_best.pth'
    model_best_ckpt_name = f'{ds}_ddlp{prefix}_best_lpips.pth'
    use_last = args.use_last if os.path.exists(os.path.join(dir_path, f'saves/{model_best_ckpt_name}')) else True
    conf_path = os.path.join(dir_path, 'hparams.json')
    with open(conf_path, 'r') as f:
        config = json.load(f)
    if use_cpu:
        device = torch.device("cpu")
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")

    ds = config['ds']
    image_size = config['image_size']
    ch = config['ch']
    enc_channels = config['enc_channels']
    prior_channels = config['prior_channels']
    use_correlation_heatmaps = config['use_correlation_heatmaps']  # use heatmaps for tracking
    enable_enc_attn = config['enable_enc_attn']  # enable attention between patches in the particle encoder
    filtering_heuristic = config["filtering_heuristic"]  # filtering heuristic to filter prior keypoints

    model = ObjectDynamicsDLP(cdim=ch, enc_channels=enc_channels, prior_channels=prior_channels,
                              image_size=image_size, n_kp=config['n_kp'],
                              learned_feature_dim=config['learned_feature_dim'],
                              pad_mode=config['pad_mode'],
                              sigma=config['sigma'],
                              dropout=config['dropout'], patch_size=config['patch_size'],
                              n_kp_enc=config['n_kp_enc'],
                              n_kp_prior=config['n_kp_prior'], kp_range=config['kp_range'],
                              kp_activation=config['kp_activation'],
                              anchor_s=config['anchor_s'],
                              use_resblock=config['use_resblock'],
                              timestep_horizon=config['timestep_horizon'], predict_delta=config['predict_delta'],
                              scale_std=config['scale_std'],
                              offset_std=config['offset_std'], obj_on_alpha=config['obj_on_alpha'],
                              obj_on_beta=config['obj_on_beta'], pint_heads=config['pint_heads'],
                              pint_layers=config['pint_layers'], pint_dim=config['pint_dim'],
                              use_correlation_heatmaps=use_correlation_heatmaps,
                              enable_enc_attn=enable_enc_attn, filtering_heuristic=filtering_heuristic,
                              use_depth=config.get('use_depth', True),
                              use_transparency=config.get('use_transparency', True),
                              use_scale=config.get('use_scale', True),
                              fixed_scale_value=config.get('fixed_scale_value', config['anchor_s']),
                              scale_mode=config.get('scale_mode', 'framewise_debug'),
                              scale_decode_mode=config.get('scale_decode_mode', 'spatial_transform_only'),
                              scale_moment_factor=config.get('scale_moment_factor', None),
                              scale_moment_eps=config.get('scale_moment_eps', 1e-6),
                              scale_moment_detach=config.get('scale_moment_detach', True),
                              scale_min=config.get('scale_min', None),
                              scale_max=config.get('scale_max', None),
                              use_recentering=config.get('use_recentering', False),
                              recenter_update_position=config.get('recenter_update_position', True),
                              recenter_weight_mode=config.get('recenter_weight_mode', 'alpha'),
                              use_fg_derived_bg_mask=config.get('use_fg_derived_bg_mask', True),
                              use_sequence_shared_bg=config.get('use_sequence_shared_bg', False),
                              use_additive_composition=config.get('use_additive_composition', False),
                              composition_mode=config.get('composition_mode', 'legacy_depth'),
                              content_mode=config.get('content_mode', 'framewise_debug'),
                              use_fixed_background=config.get('use_fixed_background', False),
                              fixed_bg_value=config.get('fixed_bg_value', 1.0),
                              learn_fixed_background=config.get('learn_fixed_background', True),
                              learn_fixed_RGB_background=config.get('learn_fixed_RGB_background', False),
                              proposal_type=config.get('proposal_type', 'patch'),
                              proposal_selection_method=config.get('proposal_selection_method', None),
                              n_proposal_candidates=config.get('n_proposal_candidates', None),
                              proposal_nms_iou_thresh=config.get('proposal_nms_iou_thresh', 0.1),
                              proposal_nms_box_size_px=config.get('proposal_nms_box_size_px', None),
                              proposal_soft_tau=config.get('proposal_soft_tau', 0.1),
                              proposal_soft_sinkhorn_iters=config.get('proposal_soft_sinkhorn_iters', 5),
                              proposal_entmax_alpha=config.get('proposal_entmax_alpha', 1.5),
                              proposal_entmax_tau=config.get('proposal_entmax_tau', 0.1),
                              proposal_soft_nms_gamma=config.get('proposal_soft_nms_gamma', 4.0),
                              proposal_soft_nms_sigma_px=config.get('proposal_soft_nms_sigma_px', 12.0),
                              proposal_slot_attention_iters=config.get('proposal_slot_attention_iters', 3),
                              proposal_slot_attention_dim=config.get('proposal_slot_attention_dim', 64),
                              proposal_slot_attention_tau=config.get('proposal_slot_attention_tau', 1.0),
                              proposal_slot_attention_use_position=config.get('proposal_slot_attention_use_position', True),
                              proposal_slot_attention_use_variance=config.get('proposal_slot_attention_use_variance', True),
                              proposal_slot_attention_use_score=config.get('proposal_slot_attention_use_score', True),
                              proposal_heatmap_temperature=config.get('proposal_heatmap_temperature', 1.0),
                              proposal_backbone=config.get('proposal_backbone', 'dilated_fcn'),
                              proposal_entropy_loss_weight=config.get('proposal_entropy_loss_weight', 0.0),
                              proposal_diversity_loss_weight=config.get('proposal_diversity_loss_weight', 0.0),
                              proposal_mask_activation=config.get('proposal_mask_activation', 'softplus'),
                              proposal_min_mass=config.get('proposal_min_mass', 1e-3),
                              proposal_min_mass_loss_weight=config.get('proposal_min_mass_loss_weight', 0.0),
                              proposal_area_loss_weight=config.get('proposal_area_loss_weight', 0.0),
                              proposal_overlap_loss_weight=config.get('proposal_overlap_loss_weight', 0.0),
                              **stage6_position_model_kwargs(config)).to(device)
    if checkpoint_path.endswith('.pth'):
        ckpt_path = checkpoint_path
    else:
        ckpt_path = os.path.join(dir_path, f'saves/{model_ckpt_name if use_last else model_best_ckpt_name}')
    
    # Load checkpoint with support for both old and new formats
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        # NEW FORMAT: Full checkpoint with optimizer and scheduler states
        model.load_state_dict(checkpoint['model_state_dict'])
        checkpoint_epoch = checkpoint.get('epoch', 'unknown')
        print(f"loaded model from {ckpt_path} (epoch {checkpoint_epoch})")
    else:
        # OLD FORMAT: Only model state_dict
        model.load_state_dict(checkpoint)
        print(f"loaded model from {ckpt_path} (old format)")
    
    model.eval()

    # create dir for results
    pred_dir = os.path.join(dir_path, 'eval')
    os.makedirs(pred_dir, exist_ok=True)

    # conditional frames
    cond_steps = cond_steps if cond_steps > 0 else config['timestep_horizon']
    val_mode = 'train' if use_train else 'test'
    results = eval_ddlp_im_metric(model, device, timestep_horizon=timestep_horizon, val_mode=val_mode, config=config,
                                  eval_dir=pred_dir, cond_steps=cond_steps, metrics=('ssim', 'psnr', 'lpips'),
                                  batch_size=batch_size)
    print(f'results: {results}')
