from abc import ABC, abstractmethod

from torch import nn

from lit_wsl.distillation.distillation_context import DistillationContext


class LossWeightSchedule(nn.Module, ABC):
    """Compute a progress-dependent multiplier for one weighted loss term."""

    @abstractmethod
    def forward(self, context: DistillationContext) -> float:
        """Return a finite multiplier for the current training progress."""
