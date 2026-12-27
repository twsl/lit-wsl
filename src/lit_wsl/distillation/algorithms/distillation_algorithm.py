from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

from lit_wsl.distillation.distillation_batch import DistillationBatch
from lit_wsl.distillation.distillation_result import DistillationResult
from lit_wsl.distillation.policies import TeacherPolicy


class DistillationAlgorithm(nn.Module, ABC):
    """Run one task-specific teacher/student training computation."""

    def student_only_forward(self, student: nn.Module, batch: DistillationBatch) -> Any:
        """Run student inference for validation, testing, and prediction."""
        return batch.student(student)

    @abstractmethod
    def forward(
        self,
        teacher: nn.Module,
        student: nn.Module,
        raw_batch: Any,
        batch: DistillationBatch,
        teacher_policy: TeacherPolicy,
        *,
        batch_idx: int,
        epoch: int,
        global_step: int,
        device: torch.device,
    ) -> DistillationResult:
        """Compute a scalar optimization objective and student output."""
