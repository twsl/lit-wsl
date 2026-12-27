"""Runtime execution for custom pretraining sources."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from lit_wsl.callbacks.pretraining.head_manager import HeadManager
from lit_wsl.callbacks.pretraining.module_resolver import resolve_module
from lit_wsl.callbacks.pretraining.pretraining_source import PretrainingSource

type SharedStepResult = tuple[
    list[Tensor],
    list[Tensor],
    list[tuple[str, Tensor | Mapping[str, Tensor]]],
]


def run_shared_step(
    root: nn.Module,
    device: torch.device,
    source: PretrainingSource,
    batch: object,
    head_manager: HeadManager,
) -> SharedStepResult:
    """Run all replacement heads for one pretraining batch.

    Args:
        root: Root model module.
        device: Device used for batch adaptation and heads.
        source: Pretraining source owning the batch and heads.
        batch: Source batch before adaptation.
        head_manager: Shared temporary-head lifecycle manager.

    Returns:
        Losses, logits, and optional named metrics.

    Raises:
        AttributeError: If configured modules cannot be resolved.
        TypeError: If batch, head, loss, or metric output types are invalid.
        ValueError: If a replacement head has no trainable parameters.
    """
    module_input, target = source.batch_adapter(batch, device)

    losses: list[Tensor] = []
    logits_list: list[Tensor] = []
    metrics: list[tuple[str, Tensor | Mapping[str, Tensor]]] = []

    representations: dict[tuple[str, int | None], Tensor] = {}
    for head in source.heads:
        representation_key = (head.target_module, id(head.representation_fn))
        representation = representations.get(representation_key)
        if representation is None:
            representation = head_manager.forward_representation(root, head, module_input)
            representations[representation_key] = representation

        head_manager.initialize_head(source, head, root, device, representation)
        replacement = resolve_module(root, head.replacement_target)
        logits = replacement(representation)
        if not isinstance(logits, Tensor):
            raise TypeError(f"replacement head {head.name!r} must return a torch.Tensor")

        loss = source.loss_fn(logits, target)
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise TypeError(f"loss for head {head.name!r} must return a scalar torch.Tensor")

        losses.append(loss)
        logits_list.append(logits)
        if source.metric_fn is not None:
            metric = source.metric_fn(logits, target)
            if not isinstance(metric, (Tensor, Mapping)):
                raise TypeError(f"metric for head {head.name!r} must return a tensor or mapping")
            metrics.append((head.name, metric))

    return losses, logits_list, metrics
