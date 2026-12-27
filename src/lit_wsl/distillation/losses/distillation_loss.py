from abc import ABC, abstractmethod

from torch import Tensor, nn

from lit_wsl.distillation.distillation_context import DistillationContext


class DistillationLoss(nn.Module, ABC):
    """Compute one scalar, named by its enclosing weighted loss term."""

    @abstractmethod
    def forward(self, context: DistillationContext) -> Tensor:
        """Compute a scalar loss from teacher, student, batch, and progress."""
