"""Losses for partially labeled multi-task training.

Every dataset labels only some tasks, so targets carry NaN for "not labeled". Both losses here
operate on logits [B, T] with one column per task in ecgai.tasks.TASK_KEYS order.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-task binary cross-entropy that ignores unlabeled entries.

    logits:     float [B, T].
    targets:    float [B, T], 1.0 positive, 0.0 negative (soft values in between are allowed),
                NaN = not labeled, ignored.
    pos_weight: optional float [T], weight of the positive term per task
                (as in torch.nn.BCEWithLogitsLoss).

    The loss is first averaged per task over that task's labeled entries, then averaged over the
    tasks that have at least one labeled entry in the batch. A task with 3 labels in the batch
    therefore weighs as much as a task with 60, so rarely labeled tasks are not drowned out.
    Returns a scalar. When nothing is labeled it returns 0 that is still attached to the graph
    (zero gradients), so the training step needs no special case.
    """
    if logits.shape != targets.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and targets {tuple(targets.shape)} differ in shape")
    labeled = ~torch.isnan(targets)
    # NaN must never reach the loss arithmetic: 0 * NaN is NaN, also in the backward pass.
    safe_targets = torch.where(labeled, targets, torch.zeros_like(targets)).to(logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, safe_targets, reduction="none", pos_weight=pos_weight)
    loss = torch.where(labeled, loss, torch.zeros_like(loss))
    n_per_task = labeled.sum(dim=0)
    has_labels = n_per_task > 0
    if not bool(has_labels.any()):
        return logits.sum() * 0.0
    per_task = loss.sum(dim=0) / n_per_task.clamp(min=1).to(loss.dtype)
    return per_task[has_labels].mean()


def kd_bce_with_logits(
    logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    task_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Distillation loss: binary cross-entropy against the teacher's tempered probabilities.

    logits:         student logits, float [B, T].
    teacher_logits: teacher logits, float [B, T]. Not differentiated through.
    task_mask:      bool [T], the tasks to distill (normally the tasks the teacher trained).
    temperature:    both logits are divided by it before the sigmoid.

    Computes BCE(sigmoid(logits / T), sigmoid(teacher_logits / T)) and averages it over all
    samples and the selected tasks. Hard labels play no role, so the teacher supplies a target
    even where the label is NaN. The classic T^2 gradient rescaling is NOT applied; fold it into
    the loss weight if you use T != 1.

    Teacher entries that are not finite (for example an ECG without a teacher prediction, stored
    as NaN) are skipped. Returns a scalar; 0 attached to the graph when nothing is selected.
    """
    if logits.shape != teacher_logits.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and teacher_logits {tuple(teacher_logits.shape)} differ in shape")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    task_mask = torch.as_tensor(task_mask, dtype=torch.bool, device=logits.device)
    if task_mask.shape != (logits.shape[1],):
        raise ValueError(f"task_mask must have shape [{logits.shape[1]}], got {tuple(task_mask.shape)}")
    teacher_logits = teacher_logits.detach()
    use = torch.isfinite(teacher_logits) & task_mask.unsqueeze(0)
    n = use.sum()
    if int(n) == 0:
        return logits.sum() * 0.0
    soft_targets = torch.sigmoid(torch.where(use, teacher_logits, torch.zeros_like(teacher_logits)) / temperature)
    loss = F.binary_cross_entropy_with_logits(logits / temperature, soft_targets.to(logits.dtype), reduction="none")
    return torch.where(use, loss, torch.zeros_like(loss)).sum() / n.to(loss.dtype)
