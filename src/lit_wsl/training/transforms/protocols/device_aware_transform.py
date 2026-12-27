from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class DeviceAwareTransform(Protocol):
    @property
    def preferred_device(self) -> torch.device | str | None:
        """Return preferred execution device, or ``None`` to use caller default."""
