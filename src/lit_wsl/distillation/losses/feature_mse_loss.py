from torch import Tensor, nn
from torch.nn import functional

from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses.distillation_loss import DistillationLoss


class FeatureMSELoss(DistillationLoss):
    """Match paired teacher and student features with optional projections."""

    def __init__(
        self,
        teacher_feature: str,
        student_feature: str,
        teacher_adapter: nn.Module | None = None,
        student_adapter: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not teacher_feature or not student_feature:
            raise ValueError("teacher_feature and student_feature must be non-empty strings")
        self.teacher_feature = teacher_feature
        self.student_feature = student_feature
        self.teacher_adapter = teacher_adapter
        self.student_adapter = student_adapter

    def forward(self, context: DistillationContext) -> Tensor:
        """Compute MSE after applying explicit feature adapters."""
        try:
            teacher = context.teacher_features[self.teacher_feature]
            student = context.student_features[self.student_feature]
        except KeyError as error:
            raise KeyError(f"Configured distillation feature {error.args[0]!r} was not captured") from error

        if self.teacher_adapter is not None:
            teacher = self.teacher_adapter(teacher)
        if self.student_adapter is not None:
            student = self.student_adapter(student)
        if not isinstance(teacher, Tensor) or not isinstance(student, Tensor):
            raise TypeError("configured feature outputs and adapters must produce Tensors")
        if teacher.shape != student.shape:
            raise ValueError(
                f"adapted teacher and student feature shapes must match, got "
                f"{tuple(teacher.shape)} and {tuple(student.shape)}"
            )
        return functional.mse_loss(student, teacher.detach())
