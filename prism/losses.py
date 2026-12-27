"""Regression, Pearson correlation and branch distillation."""

from __future__ import annotations

import torch


def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    error = (prediction - target) ** 2
    if mask is None:
        return error.mean()
    valid = mask.unsqueeze(-1).float()
    return (error * valid).sum() / valid.sum().clamp_min(1.0) / error.shape[-1]


def _pearson_1d(
    prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    prediction = prediction - prediction.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    numerator = (prediction * target).sum(dim=-1)
    denominator = (
        prediction.pow(2).sum(dim=-1).sqrt()
        * target.pow(2).sum(dim=-1).sqrt()
    ).clamp_min(eps)
    return numerator / denominator


def pearson_corr_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if mask is None:
        mask = torch.ones(
            prediction.shape[:2], dtype=torch.bool, device=prediction.device
        )
    losses: list[torch.Tensor] = []
    for batch_index in range(prediction.shape[0]):
        valid = mask[batch_index]
        if valid.sum() < 3:
            continue
        pred = prediction[batch_index, valid]
        true = target[batch_index, valid]
        losses.append(1.0 - _pearson_1d(pred, true, eps).mean())
        losses.append(1.0 - _pearson_1d(pred.t(), true.t(), eps).mean())
    if not losses:
        return torch.zeros((), device=prediction.device, dtype=prediction.dtype)
    return torch.stack(losses).mean()


def _branch_distill_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    final_prediction: torch.Tensor,
    mask: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    ground_truth = masked_mse(prediction, target, mask)
    soft_target = masked_mse(prediction, final_prediction.detach(), mask)
    return (1.0 - alpha) * ground_truth + alpha * soft_target


def compute_loss(
    output,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    fusion: bool,
    branch_reduction: str,
    corr_weight: float,
    branch_distill_alpha: float,
    branch_loss_weight: float,
    components: dict | None = None,
) -> torch.Tensor:
    mse = masked_mse(output.pred_final, target, mask)
    corr = pearson_corr_loss(output.pred_final, target, mask)
    loss = mse
    if components is not None:
        components.update(mse_final=mse.detach(), corr_loss=corr.detach())
    if fusion:
        terms = []
        for name in ("histoarchitectural", "niche", "morphological"):
            pred = getattr(output, f"pred_{name}")
            if pred is None:
                continue
            term = _branch_distill_loss(pred, target, output.pred_final, mask, branch_distill_alpha)
            terms.append(term)
            if components is not None:
                components[f"branch_{name}"] = term.detach()
        auxiliary = torch.stack(terms)
        reduced = auxiliary.mean() if branch_reduction == "mean" else auxiliary.sum()
        loss = loss + branch_loss_weight * reduced
    return loss + corr_weight * corr
