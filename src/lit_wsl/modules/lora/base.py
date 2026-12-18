"""Abstract base class for LoRA adapter modules.

Follows the ``BaseLoRAModule[ModuleType]`` pattern from ``fkodom/lora-pytorch``,
providing a generic interface that all concrete LoRA adapters must implement.

Key differences from ``lora-pytorch``:

* Explicit ``scale = alpha / rank`` applied at forward time (matches the
  original LoRA paper formulation) rather than baking the scaling into the
  initialisation weights.
* Adds a ``weight`` property for state-dict introspection.
* Designed to work with the Lightning callback injection system.
"""

from abc import abstractmethod
from typing import Generic, TypeVar

from torch import Tensor, nn


class BaseLoRAModule[ModuleType: nn.Module](nn.Module):
    """Abstract base for all LoRA adapter implementations.

    Every concrete adapter (``LoRAConv2d``, ``LoRALinear``, and others)
    must subclass this and implement:

    * ``forward(x)`` – the low-rank delta computation.
    * ``merge(module, inplace)`` – fold LoRA weights into the base module.
    * ``weight`` property – materialised low-rank weight for inspection.
    """

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """Compute the low-rank delta for input ``x``.

        Args:
            x: Input tensor (same shape expected by the base module).

        Returns:
            The additive LoRA contribution (before scaling).
        """
        ...

    @abstractmethod
    def merge(self, module: ModuleType, inplace: bool = False, scale: float = 1.0) -> ModuleType:
        """Fold LoRA weights into module and return the merged module.

        Args:
            module: Original module whose weights should be updated.
            inplace: Modify module directly instead of returning a deep copy.
            scale: Scaling factor applied to the LoRA contribution.

        Returns:
            Module with LoRA weights folded in, preserving the original type.
        """
        ...

    @property
    @abstractmethod
    def weight(self) -> Tensor:
        """Materialised low-rank weight tensor.

        Returns:
            The effective weight contribution of this LoRA adapter,
            computed as the product of the low-rank factors.
        """
        ...
