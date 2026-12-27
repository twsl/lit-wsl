from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional

from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses.distillation_loss import DistillationLoss


class TemperatureKDLoss(DistillationLoss):
    """Match teacher and student distributions with temperature-scaled KL."""

    def __init__(
        self,
        temperature: float = 4.0,
        teacher_selector: Callable[[Any], Tensor] | None = None,
        student_selector: Callable[[Any], Tensor] | None = None,
        distribution_dim: int = -1,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.teacher_selector = teacher_selector
        self.student_selector = student_selector
        self.distribution_dim = distribution_dim

    def forward(self, context: DistillationContext) -> Tensor:
        """Compute KL divergence between softened teacher and student logits."""
        teacher = self.teacher_selector(context.teacher_output) if self.teacher_selector else context.teacher_output
        student = self.student_selector(context.student_output) if self.student_selector else context.student_output
        if not isinstance(teacher, Tensor) or not isinstance(student, Tensor):
            raise TypeError("teacher and student outputs must be Tensors or selected Tensors")
        if teacher.shape != student.shape:
            raise ValueError(
                f"teacher and student output shapes must match, got {tuple(teacher.shape)} and {tuple(student.shape)}"
            )

        teacher_distribution = functional.softmax(teacher.detach() / self.temperature, dim=self.distribution_dim)
        student_log_distribution = functional.log_softmax(student / self.temperature, dim=self.distribution_dim)
        return functional.kl_div(
            student_log_distribution,
            teacher_distribution,
            reduction="batchmean",
        ) * (self.temperature**2)
