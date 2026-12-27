from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn

from lit_wsl.distillation.algorithms.distillation_algorithm import DistillationAlgorithm
from lit_wsl.distillation.distillation_batch import DistillationBatch
from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.distillation_result import DistillationResult
from lit_wsl.distillation.features import FeatureCapture, FeatureRef
from lit_wsl.distillation.losses.composite_distillation_loss import CompositeDistillationLoss
from lit_wsl.distillation.policies import TeacherPolicy


class StandardDistillationAlgorithm(DistillationAlgorithm):
    """Run one teacher and student forward, then evaluate a composite loss."""

    def __init__(
        self,
        criterion: CompositeDistillationLoss,
        teacher_features: Sequence[FeatureRef] = (),
        student_features: Sequence[FeatureRef] = (),
        teacher_output_adapter: Callable[[Any], Any] | nn.Module | None = None,
        student_output_adapter: Callable[[Any], Any] | nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(criterion, CompositeDistillationLoss):
            raise TypeError("criterion must be a CompositeDistillationLoss")
        if teacher_output_adapter is not None and not callable(teacher_output_adapter):
            raise TypeError("teacher_output_adapter must be callable")
        if student_output_adapter is not None and not callable(student_output_adapter):
            raise TypeError("student_output_adapter must be callable")
        self.criterion = criterion
        self.teacher_capture = FeatureCapture(teacher_features)
        self.student_capture = FeatureCapture(student_features)
        self.teacher_output_adapter = teacher_output_adapter
        self.student_output_adapter = student_output_adapter

    def student_only_forward(self, student: nn.Module, batch: DistillationBatch) -> Any:
        """Apply the same student output adapter outside training."""
        output = batch.student(student)
        return self.student_output_adapter(output) if self.student_output_adapter is not None else output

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
        """Capture paired outputs and return the combined distillation objective."""
        teacher_policy.set_mode(teacher)
        with teacher_policy.forward_context():
            teacher_features, raw_teacher_output = self.teacher_capture(teacher, batch.teacher)
        student_features, raw_student_output = self.student_capture(student, batch.student)

        teacher_output = (
            self.teacher_output_adapter(raw_teacher_output)
            if self.teacher_output_adapter is not None
            else raw_teacher_output
        )
        student_output = (
            self.student_output_adapter(raw_student_output)
            if self.student_output_adapter is not None
            else raw_student_output
        )
        context = DistillationContext(
            raw_batch=raw_batch,
            batch=batch,
            teacher_output=teacher_output,
            student_output=student_output,
            teacher_features=teacher_features,
            student_features=student_features,
            stage="train",
            batch_idx=batch_idx,
            epoch=epoch,
            global_step=global_step,
            device=device,
        )
        losses = self.criterion(context)
        return DistillationResult(
            total=losses.total,
            raw_losses=losses.raw_losses,
            weighted_losses=losses.weighted_losses,
            student_output=student_output,
        )
