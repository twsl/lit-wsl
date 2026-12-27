from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import Tensor


@dataclass(frozen=True, slots=True)
class DistillationResult:
    """Scalar loss and student output returned by a distillation algorithm.

    Args:
        total: Scalar loss optimized by Lightning.
        raw_losses: Named unweighted scalar losses.
        weighted_losses: Named weighted scalar losses.
        student_output: Adapted student output for downstream use.
    """

    total: Tensor
    raw_losses: Mapping[str, Tensor]
    weighted_losses: Mapping[str, Tensor]
    student_output: Any

    def __post_init__(self) -> None:
        """Require scalar loss tensors and stable loss names."""
        if not isinstance(self.total, Tensor) or self.total.numel() != 1:
            raise TypeError("total must be a scalar Tensor")
        for label, losses in (("raw_losses", self.raw_losses), ("weighted_losses", self.weighted_losses)):
            if not isinstance(losses, Mapping):
                raise TypeError(f"{label} must be a mapping")
            for name, loss in losses.items():
                if not isinstance(name, str) or not name:
                    raise ValueError(f"{label} names must be non-empty strings")
                if not isinstance(loss, Tensor) or loss.numel() != 1:
                    raise TypeError(f"{label}[{name!r}] must be a scalar Tensor")
