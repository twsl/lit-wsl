from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from lit_wsl.distillation.model_invocation import ModelInvocation


@dataclass(frozen=True, slots=True)
class DistillationBatch:
    """Model inputs and task data prepared for one distillation step.

    Args:
        teacher: Invocation for the teacher model.
        student: Invocation for the student model.
        target: Task target shared by both models and distillation losses.
        metadata: Optional task-specific values such as masks or sample indices.
    """

    teacher: ModelInvocation
    student: ModelInvocation
    target: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate model invocations and copy caller-owned metadata."""
        if not isinstance(self.teacher, ModelInvocation):
            raise TypeError("teacher must be a ModelInvocation")
        if not isinstance(self.student, ModelInvocation):
            raise TypeError("student must be a ModelInvocation")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))
