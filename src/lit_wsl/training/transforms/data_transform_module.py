from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, cast

import torch
from torch.nn import Module


class DataTransformModule[InputT, OutputT](Module, ABC):
    """Optional module base for stateful or device-movable transforms."""

    def __init__(self, preferred_device: torch.device | str | None = None) -> None:
        super().__init__()
        self._preferred_device = torch.device(preferred_device) if preferred_device is not None else None

    @property
    def preferred_device(self) -> torch.device | None:
        return self._preferred_device

    @preferred_device.setter
    def preferred_device(self, value: torch.device | str | None) -> None:
        self._preferred_device = torch.device(value) if value is not None else None

    @abstractmethod
    def forward(self, data: InputT) -> OutputT:
        """Apply transformation to data."""

    def __call__(self, data: InputT) -> OutputT:
        return cast(OutputT, super().__call__(data))
