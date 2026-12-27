from collections.abc import Generator
from contextlib import contextmanager

import torch
from torch import nn

from lit_wsl.distillation.policies.teacher_policy import TeacherPolicy


class FrozenTeacherPolicy(TeacherPolicy):
    """Keep teacher parameters frozen and teacher modules in evaluation mode."""

    def prepare(self, teacher: nn.Module) -> None:
        """Disable teacher gradients and evaluation-state side effects."""
        for parameter in teacher.parameters():
            parameter.requires_grad = False
        self.set_mode(teacher)

    def set_mode(self, teacher: nn.Module) -> None:
        """Keep every teacher submodule in evaluation mode."""
        teacher.eval()

    @contextmanager
    def forward_context(self) -> Generator[None]:
        """Disable graph construction during teacher inference."""
        with torch.no_grad():
            yield
