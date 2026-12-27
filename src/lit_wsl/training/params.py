from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LRScheduler


# Use function to allow serialization with pickle
def default_lr_scheduler_params(optimizer: Optimizer) -> dict[str, Any]:
    """Default parameters for CosineAnnealingWarmRestarts.

    Args:
        optimizer: The optimizer instance.

    Returns:
        Dictionary of scheduler parameters.
    """
    return {"T_0": 1024}


@dataclass
class LightningModuleBackpropParams:
    """Backpropagation parameters for Lightning modules.

    Attributes:
        learning_rate: Initial learning rate.
        optimizer: Optimizer class.
        optimizer_params: Additional optimizer parameters.
        lr_scheduler: Learning rate scheduler class.
        lr_scheduler_params: Function to generate scheduler parameters.
    """

    learning_rate: float | None = 1e-4
    optimizer: type[Optimizer] | Callable[..., Optimizer] = AdamW
    optimizer_params: dict[str, Any] = field(default_factory=lambda: {"weight_decay": 0.0005})
    lr_scheduler: type[LRScheduler] | Callable[..., LRScheduler] | None = CosineAnnealingWarmRestarts
    lr_scheduler_params: Callable[[Optimizer], dict[str, Any]] | None = field(
        default_factory=lambda: default_lr_scheduler_params
    )
