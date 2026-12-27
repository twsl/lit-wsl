from collections.abc import Sequence

from torch import Tensor, nn

from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses.loss_breakdown import LossBreakdown
from lit_wsl.distillation.losses.weighted_distillation_loss import WeightedDistillationLoss


class CompositeDistillationLoss(nn.Module):
    """Combine independent scalar loss terms into one Lightning objective."""

    def __init__(self, terms: Sequence[WeightedDistillationLoss]) -> None:
        super().__init__()
        if not terms:
            raise ValueError("terms must contain at least one WeightedDistillationLoss")
        if not all(isinstance(term, WeightedDistillationLoss) for term in terms):
            raise TypeError("terms entries must be WeightedDistillationLoss instances")
        names = [term.name for term in terms]
        if len(names) != len(set(names)):
            raise ValueError("weighted loss names must be unique")
        self._terms = tuple(terms)
        self.terms = nn.ModuleList(terms)

    def forward(self, context: DistillationContext) -> LossBreakdown:
        """Evaluate every term and sum its weighted scalar contribution."""
        raw_losses: dict[str, Tensor] = {}
        weighted_losses: dict[str, Tensor] = {}
        for term in self._terms:
            raw, weighted = term(context)
            raw_losses[term.name] = raw
            weighted_losses[term.name] = weighted

        weighted_values = tuple(weighted_losses.values())
        total = weighted_values[0]
        for weighted in weighted_values[1:]:
            total = total + weighted
        return LossBreakdown(total, raw_losses, weighted_losses)
