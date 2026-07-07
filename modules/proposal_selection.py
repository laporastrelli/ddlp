"""
Proposal selection helpers for DDLP dense proposal modules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.ops as ops
except Exception:  # pragma: no cover - surfaced when NMS is requested
    ops = None


LEGACY_SELECTION_METHODS = {"", "legacy", "current", "default", "none", None}
TOPK_VARIANCE_METHODS = {"variance", "topk_variance", "variance_topk"}
NMS_METHODS = {"variance_nms", "nms", "proposal_nms"}
SOFT_ASSIGNMENT_METHODS = {"soft_assignment", "soft", "sinkhorn_soft_assignment"}
ENTMAX_METHODS = {"soft_nms_entmax", "entmax_nms", "differentiable_nms"}
SLOT_ATTENTION_METHODS = {"slot_attention", "proposal_slot_attention"}


def normalize_proposal_selection_method(method):
    if method is None:
        return "legacy"
    return str(method).strip().lower()


def is_legacy_proposal_selection(method):
    return normalize_proposal_selection_method(method) in LEGACY_SELECTION_METHODS


def proposal_scores_from_variance(var):
    """
    Convert proposal variances to confidence-like scores.

    Higher scores mean lower proposal uncertainty.
    """
    return -var.sum(dim=-1)


def standardize_scores(scores, eps=1e-6):
    """
    Normalize proposal scores per sample.

    The dense proposal scores are variance-derived and can have very different
    scales across proposal modules, so soft selectors use a normalized score.
    """
    scores = scores - scores.mean(dim=-1, keepdim=True)
    return scores / scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)


def _gather_points(points, indices):
    batch_indices = torch.arange(points.shape[0], device=points.device).view(-1, 1)
    return points[batch_indices, indices]


def sparsemax(logits, dim=-1):
    """
    Sparsemax projection onto the probability simplex.
    """
    logits = logits - logits.max(dim=dim, keepdim=True).values
    zs = torch.sort(logits, dim=dim, descending=True).values
    range_shape = [1] * logits.ndim
    range_shape[dim] = logits.shape[dim]
    ks = torch.arange(1, logits.shape[dim] + 1, device=logits.device, dtype=logits.dtype).view(range_shape)
    cssv = zs.cumsum(dim=dim) - 1.0
    support = ks * zs > cssv
    k_z = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = cssv.gather(dim, k_z - 1) / k_z.to(logits.dtype)
    return torch.clamp(logits - tau, min=0.0)


def entmax_bisect(logits, alpha=1.5, dim=-1, n_iter=50, eps=1e-6):
    """
    Entmax transformation with bisection.

    alpha=1 gives softmax, alpha=2 gives sparsemax, and values in between give
    differentiable sparse simplex weights.
    """
    alpha = float(alpha)
    if alpha <= 1.0 + eps:
        return torch.softmax(logits, dim=dim)
    if alpha >= 2.0 - eps:
        return sparsemax(logits, dim=dim)

    logits = logits - logits.max(dim=dim, keepdim=True).values
    logits = logits * (alpha - 1.0)
    max_val = logits.max(dim=dim, keepdim=True).values
    n = logits.shape[dim]
    tau_lo = max_val - 1.0
    tau_hi = max_val - (1.0 / float(n)) ** (alpha - 1.0)
    power = 1.0 / (alpha - 1.0)

    for _ in range(int(n_iter)):
        tau = (tau_lo + tau_hi) / 2.0
        probs = torch.clamp(logits - tau, min=0.0) ** power
        too_large = probs.sum(dim=dim, keepdim=True) >= 1.0
        tau_lo = torch.where(too_large, tau, tau_lo)
        tau_hi = torch.where(too_large, tau_hi, tau)

    tau = (tau_lo + tau_hi) / 2.0
    probs = torch.clamp(logits - tau, min=0.0) ** power
    return probs / probs.sum(dim=dim, keepdim=True).clamp_min(eps)


def select_topk_variance(kp, var, k):
    """
    Select k proposals with the smallest summed variance.

    kp: [batch_size, n_proposals, 2]
    var: [batch_size, n_proposals, d]
    """
    k = min(int(k), kp.shape[1])
    scores = proposal_scores_from_variance(var)
    _, indices = torch.topk(scores, k=k, dim=-1, largest=True)
    return _gather_points(kp, indices), indices


def _boxes_from_kp(kp, image_size, box_size_px):
    size = float(image_size)
    half = float(box_size_px) / 2.0
    kp_norm = 0.5 + kp / 2.0
    y = kp_norm[..., 0] * (size - 1.0)
    x = kp_norm[..., 1] * (size - 1.0)
    x1 = (x - half).clamp(0.0, size - 1.0)
    y1 = (y - half).clamp(0.0, size - 1.0)
    x2 = (x + half).clamp(0.0, size - 1.0)
    y2 = (y + half).clamp(0.0, size - 1.0)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def select_variance_nms(kp, var, k, image_size, box_size_px, iou_thresh):
    """
    Select proposals by variance score, suppressing overlapping fixed boxes.
    """
    if ops is None:
        raise ImportError("torchvision.ops is required for variance_nms proposal selection")

    k = min(int(k), kp.shape[1])
    scores = proposal_scores_from_variance(var)
    boxes = _boxes_from_kp(kp, image_size=image_size, box_size_px=box_size_px)
    selected = []
    for batch_idx in range(kp.shape[0]):
        keep = ops.nms(boxes[batch_idx].float(), scores[batch_idx].float(), float(iou_thresh))
        keep = keep[:k]
        if keep.numel() < k:
            order = torch.argsort(scores[batch_idx], descending=True)
            keep_set = set(int(v) for v in keep.detach().cpu().tolist())
            fill = [int(v) for v in order.detach().cpu().tolist() if int(v) not in keep_set]
            if fill:
                fill = torch.as_tensor(fill[: k - keep.numel()], dtype=torch.long, device=kp.device)
                keep = torch.cat([keep, fill], dim=0)
        selected.append(keep)
    indices = torch.stack(selected, dim=0)
    return _gather_points(kp, indices), indices


def select_soft_nms_entmax(kp, var, k, image_size, tau=0.1, alpha=1.5,
                           gamma=4.0, sigma_px=12.0):
    """
    Differentiable soft-NMS style proposal readout using entmax weights.

    Each slot softly reads one anchor from all proposals. After each readout,
    nearby proposals are suppressed with a Gaussian penalty before the next
    slot is read.
    """
    k = min(int(k), kp.shape[1])
    tau = max(float(tau), 1e-6)
    alpha = float(alpha)
    gamma = float(gamma)
    sigma_norm = 2.0 * float(sigma_px) / max(float(image_size - 1), 1.0)
    sigma_norm = max(sigma_norm, 1e-6)

    scores = standardize_scores(proposal_scores_from_variance(var))
    current_scores = scores
    selected = []
    weights_list = []
    for _ in range(k):
        weights = entmax_bisect(current_scores / tau, alpha=alpha, dim=-1)
        anchor = torch.matmul(weights.unsqueeze(1), kp).squeeze(1)
        selected.append(anchor)
        weights_list.append(weights)
        dist2 = ((kp - anchor.unsqueeze(1)) ** 2).sum(dim=-1)
        penalty = gamma * torch.exp(-dist2 / (2.0 * sigma_norm ** 2))
        current_scores = current_scores - penalty

    weights = torch.stack(weights_list, dim=1)
    selected = torch.stack(selected, dim=1)
    indices = weights.argmax(dim=-1)
    return selected, indices, weights


class ProposalSlotAttention(nn.Module):
    """
    Learned soft selector that maps N candidate proposal features to K anchors.
    """

    def __init__(self, input_dim, n_slots, slot_dim=64, iters=3, tau=1.0, eps=1e-8):
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_slots = int(n_slots)
        self.slot_dim = int(slot_dim)
        self.iters = int(iters)
        self.tau = float(tau)
        self.eps = float(eps)

        self.slots = nn.Parameter(torch.randn(1, self.n_slots, self.slot_dim) * 0.02)
        self.norm_inputs = nn.LayerNorm(self.input_dim)
        self.norm_slots = nn.LayerNorm(self.slot_dim)
        self.norm_mlp = nn.LayerNorm(self.slot_dim)
        self.to_q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.to_k = nn.Linear(self.input_dim, self.slot_dim, bias=False)
        self.to_v = nn.Linear(self.input_dim, self.slot_dim, bias=False)
        self.gru = nn.GRUCell(self.slot_dim, self.slot_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.slot_dim, self.slot_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.slot_dim * 2, self.slot_dim),
        )

    def forward(self, kp, features):
        batch_size = kp.shape[0]
        tau = max(self.tau, 1e-6)
        features = self.norm_inputs(features)
        keys = self.to_k(features)
        values = self.to_v(features)
        slots = self.slots.expand(batch_size, -1, -1)

        for _ in range(max(self.iters, 1)):
            slots_prev = slots
            queries = self.to_q(self.norm_slots(slots)) * (self.slot_dim ** -0.5)
            logits = torch.einsum("bkd,bnd->bkn", queries, keys) / tau
            attn = F.softmax(logits, dim=1) + self.eps
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            updates = torch.einsum("bkn,bnd->bkd", attn, values)
            slots = self.gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim),
            ).view(batch_size, self.n_slots, self.slot_dim)
            slots = slots + self.mlp(self.norm_mlp(slots))

        queries = self.to_q(self.norm_slots(slots)) * (self.slot_dim ** -0.5)
        logits = torch.einsum("bkd,bnd->bkn", queries, keys) / tau
        weights = F.softmax(logits, dim=-1)
        selected = torch.matmul(weights, kp)
        indices = weights.argmax(dim=-1)
        return selected, indices, weights


def soft_assign_proposals(kp, scores, queries, tau=0.1, sinkhorn_iters=5):
    """
    Softly assign dense proposals to query slots.

    kp: [batch_size, n_proposals, 2]
    scores: [batch_size, n_proposals]
    queries: [batch_size, n_slots, 2]

    Returns assigned anchors [batch_size, n_slots, 2] and assignment weights
    [batch_size, n_slots, n_proposals].
    """
    tau = max(float(tau), 1e-6)
    scores = standardize_scores(scores)
    dist2 = ((queries.unsqueeze(2) - kp.unsqueeze(1)) ** 2).sum(dim=-1)
    logits = (scores.unsqueeze(1) - dist2) / tau

    if int(sinkhorn_iters) > 0:
        weights = torch.exp(logits - logits.amax(dim=(-2, -1), keepdim=True))
        for _ in range(int(sinkhorn_iters)):
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            weights = weights / weights.sum(dim=-2, keepdim=True).clamp_min(1e-8)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        weights = torch.softmax(logits, dim=-1)

    assigned = torch.matmul(weights, kp)
    return assigned, weights
