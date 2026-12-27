from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """Aggregate scalar loss and named raw and weighted contributions."""

    total: Tensor
    raw_losses: Mapping[str, Tensor]
    weighted_losses: Mapping[str, Tensor]
