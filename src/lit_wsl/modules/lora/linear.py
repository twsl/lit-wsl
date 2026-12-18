"""Low-rank adapter module for ``nn.Linear`` layers.

Follows the raw-parameter approach from ``fkodom/lora-pytorch``: two
``nn.Parameter`` matrices ``in_proj (in_features, rank)`` and
``out_proj (rank, out_features)`` with a forward of
``dropout(x) @ in_proj @ out_proj``.

Key difference from ``lora-pytorch``: scaling is *not* baked into the
initialisation - the ``LoRA`` wrapper applies ``scale = alpha / rank`` at
forward time.
"""

from copy import deepcopy
from math import sqrt

import torch
from torch import Tensor, nn

from lit_wsl.modules.lora.base import BaseLoRAModule


class LoRALinear(BaseLoRAModule[nn.Linear]):
    """Low-rank adapter for ``nn.Linear`` layers.

    The forward computation is::

        delta = dropout(x) @ in_proj @ out_proj

    Weight merging computes ``lora_weight = einsum('i r, r o -> o i',
    in_proj, out_proj)`` and adds it to ``module.weight``.

    Args:
        in_features: Input feature dimension of the base Linear.
        out_features: Output feature dimension of the base Linear.
        rank: Low-rank dimension.
        dropout: Dropout probability applied before ``in_proj``.
        device: Device for parameter allocation.
        dtype: Data type for parameter allocation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        dropout: float = 0.0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize low-rank linear factors.

        Args:
            in_features: Input feature dimension of the base Linear layer.
            out_features: Output feature dimension of the base Linear layer.
            rank: Low-rank dimension.
            dropout: Dropout probability applied before the input projection.
            device: Device for parameter allocation.
            dtype: Data type for parameter allocation.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank

        self.in_proj = nn.Parameter(
            torch.empty((in_features, rank), device=device, dtype=dtype),
            requires_grad=True,
        )
        self.out_proj = nn.Parameter(
            torch.empty((rank, out_features), device=device, dtype=dtype),
            requires_grad=True,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Kaiming-uniform on in_proj; zeros on out_proj
        nn.init.kaiming_uniform_(self.in_proj, a=sqrt(5))
        nn.init.zeros_(self.out_proj)

    def forward(self, x: Tensor) -> Tensor:
        """Compute low-rank delta: ``dropout(x) @ in_proj @ out_proj``.

        Args:
            x: Input tensor ``(*, in_features)``.

        Returns:
            Additive LoRA contribution ``(*, out_features)``
            (before scaling).
        """
        return self.dropout(x) @ self.in_proj @ self.out_proj

    @torch.no_grad()
    def merge(self, module: nn.Linear, inplace: bool = False, scale: float = 1.0) -> nn.Linear:
        """Fold LoRA weights into *module*.

        Args:
            module: Original Linear layer.
            inplace: Modify module in place.
            scale: Scaling factor applied to the LoRA contribution.

        Returns:
            Linear layer with LoRA contribution folded in.
        """
        lora_weight = torch.einsum("i r, r o -> o i", self.in_proj, self.out_proj)

        if inplace:
            module.weight.data.add_(lora_weight, alpha=scale)
            return module

        out = deepcopy(module)
        out.weight.data.add_(lora_weight, alpha=scale)
        return out

    @property
    def weight(self) -> Tensor:
        """Materialised low-rank weight ``(out_features, in_features)``.

        Returns:
            The effective weight contribution of this adapter.
        """
        return torch.einsum("i r, r o -> o i", self.in_proj, self.out_proj)

    def __repr__(self) -> str:
        """Return a concise string representation of this adapter."""
        return (
            f"{self.__class__.__name__}("
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank})"
        )
