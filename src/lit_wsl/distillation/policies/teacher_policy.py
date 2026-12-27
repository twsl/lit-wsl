from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager

from torch import nn


class TeacherPolicy(nn.Module, ABC):
    """Control teacher trainability, mode, forward context, and post-step updates."""

    def prepare(self, teacher: nn.Module) -> None:
        """Prepare teacher state before training starts."""

    @abstractmethod
    def set_mode(self, teacher: nn.Module) -> None:
        """Restore teacher training mode required by the policy."""

    @contextmanager
    def forward_context(self) -> Generator[None]:
        """Context used for teacher forward and feature capture."""
        yield

    def after_optimizer_step(self, teacher: nn.Module, student: nn.Module) -> None:
        """Apply policy state after one successful optimizer step."""
        del teacher, student
