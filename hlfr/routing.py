"""Functional PyTorch reference. No process group or dispatcher required."""

import math

import torch
from torch import Tensor


@torch.no_grad()
def bias_delta(
    counts: Tensor,
    ep_size: int,
    *,
    eta: float = 0.001,
    rho: float = 0.001,
    clip: float = 0.10,
) -> Tensor:
    """Return the FP32 increment for the next optimizer step.

    counts[..., e] contains already reduced assignment counts for expert e.
    Each row represents an independent MoE layer. Expert IDs must be contiguous
    by destination, with equally many experts per GPU. Set rho=0 for E10.
    The caller supplies finite nonnegative counts and owns the persistent bias.
    """
    if counts.ndim == 0 or counts.size(-1) == 0:
        raise ValueError("Expected an expert dimension of positive length")
    if ep_size < 1 or counts.size(-1) % ep_size:
        raise ValueError("ep_size must evenly divide the number of experts")
    if not all(math.isfinite(x) for x in (eta, rho, clip)) or min(eta, rho) < 0 or clip <= 0:
        raise ValueError("Expected finite nonnegative rates and a positive clip scale")

    c = counts.float()
    expert = eta * (c.mean(-1, keepdim=True) - c).sign()
    if rho == 0 or ep_size == 1:
        return expert

    loads = c.unflatten(-1, (ep_size, -1)).sum(-1)
    mean = loads.mean(-1, keepdim=True)
    # Empty layers get zero correction. Never read a GPU scalar on the host.
    error = (mean - loads) / mean.clamp_min(torch.finfo(torch.float32).tiny)
    device = (error / clip).clamp(-1, 1)
    device = device - device.mean(-1, keepdim=True)
    return (expert.unflatten(-1, (ep_size, -1)) + rho * device.unsqueeze(-1)).flatten(-2)


def route(
    logits: Tensor,
    bias: Tensor,
    top_k: int,
    *,
    groups: int = 1,
    keep_groups: int = 1,
) -> tuple[Tensor, Tensor]:
    """Return expert IDs and normalized, unbiased sigmoid weights for one layer.

    Optional contiguous routing groups are independent of expert placement.
    Groups compete by the sum of their two highest bias-adjusted scores.
    """
    if logits.ndim < 1 or bias.shape != logits.shape[-1:]:
        raise ValueError("Expected logits [..., experts] and bias [experts]")
    n = logits.size(-1)
    if not 1 <= keep_groups <= groups or n % groups:
        raise ValueError("Invalid group count or keep_groups")
    if not 1 <= top_k <= keep_groups * (n // groups):
        raise ValueError("top_k exceeds eligible expert count or is nonpositive")
    affinity = logits.float().sigmoid()
    scores = affinity + bias.detach().float()
    if keep_groups < groups:
        if n // groups < 2:
            raise ValueError("Group scoring requires two experts per group")
        parts = scores.unflatten(-1, (groups, -1))
        best = parts.topk(2).values.sum(-1).topk(keep_groups).indices
        mask = torch.zeros_like(parts[..., 0], dtype=torch.bool).scatter_(-1, best, True)
        scores = parts.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(-2)
    ids = scores.topk(top_k).indices
    weights = affinity.gather(-1, ids)
    return ids, weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
