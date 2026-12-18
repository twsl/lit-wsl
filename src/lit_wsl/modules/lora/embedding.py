"""Low-rank adapter module for ``nn.Embedding`` layers.

Follows the same ``in_proj / out_proj`` raw-parameter pattern as
``fkodom/lora-pytorch``, using ``F.embedding`` on the materialised
low-rank weight.
"""

from __future__ import annotations

from copy import deepcopy
from math import sqrt

import torch
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812

from lit_wsl.modules.lora.base import BaseLoRAModule


class LoRAEmbedding(BaseLoRAModule[nn.Embedding]):
    """Low-rank adapter for ``nn.Embedding`` layers.

    The forward computation is::

        delta = F.embedding(x, in_proj @ out_proj)

    Weight merging adds ``einsum('i r, r o -> i o', in_proj, out_proj)``
    to ``module.weight``.

    Args:
        num_embeddings: Size of the embedding dictionary.
        embedding_dim: Size of each embedding vector.
        rank: Low-rank dimension.
        sparse: Whether to use sparse gradients (matching base).
        device: Device for parameter allocation.
        dtype: Data type for parameter allocation.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        rank: int,
        sparse: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize low-rank embedding factors.

        Args:
            num_embeddings: Size of the embedding dictionary.
            embedding_dim: Size of each embedding vector.
            rank: Low-rank dimension.
            sparse: Whether embedding gradients should be sparse.
            device: Device for parameter allocation.
            dtype: Data type for parameter allocation.
        """
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.rank = rank
        self.sparse = sparse

        self.in_proj = nn.Parameter(
            torch.empty((num_embeddings, rank), device=device, dtype=dtype),
            requires_grad=True,
        )
        self.out_proj = nn.Parameter(
            torch.empty((rank, embedding_dim), device=device, dtype=dtype),
            requires_grad=True,
        )

        # Kaiming-uniform on in_proj; zeros on out_proj
        nn.init.kaiming_uniform_(self.in_proj, a=sqrt(5))
        nn.init.zeros_(self.out_proj)

    def forward(self, x: Tensor) -> Tensor:
        """Compute low-rank embedding delta.

        Args:
            x: Index tensor (same shape expected by the base Embedding).

        Returns:
            Additive LoRA contribution (before scaling).
        """
        return F.embedding(x, self.weight, sparse=self.sparse)

    @torch.no_grad()
    def merge(
        self,
        module: nn.Embedding,
        inplace: bool = False,
        scale: float = 1.0,
    ) -> nn.Embedding:
        """Fold LoRA weights into the base Embedding.

        Args:
            module: Original Embedding layer.
            inplace: Modify module in place.
            scale: Scaling factor applied to the LoRA contribution.

        Returns:
            Embedding with LoRA contribution folded in.
        """
        lora_weight = torch.einsum("i r, r o -> i o", self.in_proj, self.out_proj)

        if inplace:
            module.weight.data.add_(lora_weight, alpha=scale)
            return module

        out = deepcopy(module)
        out.weight.data.add_(lora_weight, alpha=scale)
        return out

    @property
    def weight(self) -> Tensor:
        """Materialised low-rank weight ``(num_embeddings, embedding_dim)``.

        Returns:
            The effective weight contribution of this adapter.
        """
        return torch.einsum("i r, r o -> i o", self.in_proj, self.out_proj)

    def __repr__(self) -> str:
        """Return a concise string representation of this adapter."""
        return (
            f"{self.__class__.__name__}("
            f"num_embeddings={self.num_embeddings}, "
            f"embedding_dim={self.embedding_dim}, "
            f"rank={self.rank})"
        )
