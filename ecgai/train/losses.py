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
    *,
    labels: torch.Tensor | None = None,
    labeled_weight: float = 1.0,
) -> torch.Tensor:
    """Distillation loss: binary cross-entropy against the teacher's tempered probabilities.

    logits:         student logits, float [B, T].
    teacher_logits: teacher logits, float [B, T]. Not differentiated through.
    task_mask:      bool [T], the tasks to distill (normally the tasks the teacher trained).
    temperature:    both logits are divided by it before the sigmoid.
    labels:         optional hard labels, float [B, T], NaN = not labeled. Only used to tell
                    which entries have a hard label; needed when labeled_weight is not 1.
    labeled_weight: weight of the distillation term on entries that HAVE a hard label.
                    1 (default) treats all entries alike, 0 distills only where the label is
                    missing, values in between down-weight the labeled entries.

    Computes BCE(sigmoid(logits / T), sigmoid(teacher_logits / T)) and averages it over all
    samples and the selected tasks. With the defaults hard labels play no role, so the teacher
    supplies a target even where the label is NaN. The classic T^2 gradient rescaling is NOT
    applied; fold it into the loss weight if you use T != 1.

    Why labeled_weight exists: the teacher's logits for training rows are in-sample (it was
    fitted on those very labels), so on labeled entries the soft target partly repeats the hard
    label, including label noise the teacher memorized. On entries without a label the teacher
    was never fitted to that task's label, and that is where distillation adds information.

    The sum of weighted terms is divided by the number of selected entries, whatever their
    weight. So lowering labeled_weight removes gradient from the labeled entries only; the
    gradient on unlabeled entries does not change, and the loss moves smoothly with the weight.

    Teacher entries that are not finite (for example an ECG without a teacher prediction, stored
    as NaN) are skipped. Returns a scalar; 0 attached to the graph when nothing is selected.
    """
    if logits.shape != teacher_logits.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and teacher_logits {tuple(teacher_logits.shape)} differ in shape")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if labeled_weight < 0:
        raise ValueError("labeled_weight must not be negative")
    if labels is None and labeled_weight != 1.0:
        raise ValueError("labeled_weight other than 1 needs the hard labels (labels=...)")
    if labels is not None and labels.shape != logits.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} differ in shape")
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
    if labels is not None and labeled_weight != 1.0:
        has_label = ~torch.isnan(labels.detach().to(logits.device))
        loss = torch.where(has_label, loss * labeled_weight, loss)
    return torch.where(use, loss, torch.zeros_like(loss)).sum() / n.to(loss.dtype)
