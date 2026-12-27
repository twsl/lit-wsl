from math import isfinite

from torch import Tensor, nn

from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses.distillation_loss import DistillationLoss
from lit_wsl.distillation.losses.loss_weight_schedule import LossWeightSchedule


class WeightedDistillationLoss(nn.Module):
    """Bind a named loss to a static weight and optional progress schedule."""

    def __init__(
        self,
        name: str,
        loss: DistillationLoss,
        weight: float = 1.0,
        schedule: LossWeightSchedule | None = None,
    ) -> None:
        super().__init__()
        if not name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(loss, DistillationLoss):
            raise TypeError("loss must be a DistillationLoss")
        if not isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and non-negative")
        if schedule is not None and not isinstance(schedule, LossWeightSchedule):
            raise TypeError("schedule must be a LossWeightSchedule")
        self.name = name
        self.loss = loss
        self.weight = weight
        self.schedule = schedule

    def forward(self, context: DistillationContext) -> tuple[Tensor, Tensor]:
        """Return raw and weighted scalar losses for one term."""
        raw = self.loss(context)
        if not isinstance(raw, Tensor) or raw.numel() != 1:
            raise TypeError(f"loss {self.name!r} must return a scalar Tensor")
        multiplier = 1.0 if self.schedule is None else self.schedule(context)
        if not isinstance(multiplier, (int, float)) or isinstance(multiplier, bool):
            raise TypeError(f"schedule for loss {self.name!r} must return a number")
        if not isfinite(multiplier) or multiplier < 0:
            raise ValueError(f"schedule for loss {self.name!r} must return a finite non-negative value")
        return raw, raw * (self.weight * multiplier)
