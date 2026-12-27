from typing import Literal

from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses.loss_weight_schedule import LossWeightSchedule


class LinearWarmupSchedule(LossWeightSchedule):
    """Linearly increase a loss weight by epoch or optimizer step."""

    def __init__(self, duration: int, unit: Literal["epoch", "step"] = "epoch") -> None:
        super().__init__()
        if duration <= 0:
            raise ValueError("duration must be positive")
        if unit not in {"epoch", "step"}:
            raise ValueError("unit must be 'epoch' or 'step'")
        self.duration = duration
        self.unit = unit

    def forward(self, context: DistillationContext) -> float:
        """Return a value from zero to one over the configured duration."""
        progress = context.epoch if self.unit == "epoch" else context.global_step
        return min(progress / self.duration, 1.0)
