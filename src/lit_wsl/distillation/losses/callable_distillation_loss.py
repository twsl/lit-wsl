from collections.abc import Callable

from torch import Tensor

from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses.distillation_loss import DistillationLoss


class CallableDistillationLoss(DistillationLoss):
    """Adapt a context callable as a distillation loss module."""

    def __init__(self, loss_fn: Callable[[DistillationContext], Tensor]) -> None:
        super().__init__()
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        self.loss_fn = loss_fn

    def forward(self, context: DistillationContext) -> Tensor:
        """Compute a scalar loss using the configured callable."""
        loss = self.loss_fn(context)
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise TypeError("loss_fn must return a scalar Tensor")
        return loss
