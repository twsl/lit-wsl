"""Generic LoRA wrapper and module-level utility functions.

Provides ``LoRA[ModuleType]`` - a generic wrapper that pairs a frozen base
module with a trainable ``BaseLoRAModule`` adapter - plus free functions
``enable_lora``, ``disable_lora``, ``merge_lora``, and ``remove_lora`` that
operate recursively on an entire model tree.

Design notes vs ``fkodom/lora-pytorch``
---------------------------------------
* We keep an explicit ``scale = alpha / rank`` multiplier applied at forward
  time.  ``lora-pytorch`` bakes the scaling into the initialisation of
  ``in_proj`` / ``in_conv`` weights, which makes it harder to adjust ``alpha``
  after construction.
* ``parameters()`` is **not** overridden - callers rely on
  ``requires_grad=False`` on frozen base weights instead.  This is cleaner
  for Lightning's automatic parameter-group management.
* The primary integration path remains the ``LoRAFinetuning`` Lightning
  callback.
"""

from collections.abc import Callable
from copy import deepcopy
from typing import Any, Generic, TypeVar, cast

from torch import Tensor, nn

from lit_wsl.modules.lora.base import BaseLoRAModule

ModuleType = TypeVar("ModuleType", bound=nn.Module)


class LoRA[ModuleType: nn.Module](nn.Module):
    """Generic LoRA wrapper pairing a frozen module with a trainable adapter.

    The forward pass computes::

        y = module(x) + scale * lora_module(x)  # when enabled
        y = module(x)  # when disabled

    If ``lora_module`` is ``None`` the wrapper is transparent (used at the
    root of a recursively-wrapped model).

    Args:
        module: The original (frozen) module.
        lora_module: The low-rank adapter, or ``None`` for a transparent
            root wrapper.
        alpha: Scaling numerator (``scale = alpha / rank``).
        rank: Low-rank dimension.
        enabled: Whether the LoRA contribution is active.
    """

    def __init__(
        self,
        module: ModuleType,
        lora_module: BaseLoRAModule | None,
        alpha: float = 1.0,
        rank: int = 1,
        enabled: bool = True,
        freeze_base: bool = True,
    ) -> None:
        """Initialize a frozen base module and trainable LoRA adapter.

        Args:
            module: Base module to wrap and freeze.
            lora_module: Low-rank adapter, or ``None`` for a transparent wrapper.
            alpha: Numerator of the LoRA scaling factor.
            rank: Low-rank dimension used to compute the scaling factor.
            enabled: Whether the LoRA contribution starts active.
            freeze_base: Whether to freeze base-module parameters.
        """
        super().__init__()
        self.module = module
        self.lora_module = lora_module
        self.alpha = alpha
        self.rank = rank
        self.scale: float = alpha / rank if rank > 0 else 1.0
        self._enabled = enabled and lora_module is not None
        lora_forward = getattr(lora_module, "lora_forward", None) if lora_module is not None else None
        self._lora_forward: Callable[..., Tensor] | None = (
            cast(Callable[..., Tensor], lora_forward) if callable(lora_forward) else None
        )
        self._base_requires_grad = {name: param.requires_grad for name, param in self.module.named_parameters()}

        if freeze_base:
            for param in self.module.parameters():
                param.requires_grad = False

    def _restore_base_requires_grad(self) -> None:
        """Restore base parameter training states saved during wrapping."""
        for name, param in self.module.named_parameters():
            param.requires_grad = self._base_requires_grad.get(name, param.requires_grad)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        """Forward pass with optional LoRA contribution.

        When the adapter provides a ``lora_forward`` method (e.g.
        ``LoRAMultiheadAttention``) the entire forward is delegated to it
        because the simple additive ``module(x) + scale * adapter(x)``
        pattern does not apply.  For all other adapters the standard
        additive path is used.

        Args:
            x: Input tensor.
            *args: Forwarded to the base module.
            **kwargs: Forwarded to the base module.

        Returns:
            Base output, optionally augmented by the LoRA delta.
        """
        # Custom forward path (e.g. MultiheadAttention)
        if self._enabled and self._lora_forward is not None:
            return self._lora_forward(
                self.module,
                self.scale,
                self.training,
                x,
                *args,
                **kwargs,
            )

        # Standard additive path
        base_forward = cast(Callable[..., Tensor], self.module)
        y = base_forward(x, *args, **kwargs)
        if self._enabled and self.lora_module is not None:
            y = y + self.scale * self.lora_module(x)
        return y

    # ------------------------------------------------------------------
    # Enable / disable
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        """Whether the LoRA contribution is currently active."""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Set whether the LoRA contribution is active.

        Args:
            value: Whether to enable the LoRA contribution.
        """
        self._enabled = value and self.lora_module is not None

    def enable_lora(self) -> None:
        """Recursively enable LoRA across this module tree."""
        enable_lora(self)

    def disable_lora(self) -> None:
        """Recursively disable LoRA across this module tree."""
        disable_lora(self)

    # ------------------------------------------------------------------
    # Merge / remove
    # ------------------------------------------------------------------

    def merge_lora(self, inplace: bool = False) -> ModuleType:
        """Fold LoRA weights into the base module and return it.

        Args:
            inplace: Whether to modify the base module in place.

        Returns:
            The merged module with the same type as the original.
        """
        return merge_lora(self, inplace=inplace)  # type: ignore[return-value]

    def remove_lora(self, inplace: bool = False) -> ModuleType:
        """Strip LoRA wrappers and return the original module.

        Args:
            inplace: Whether to modify the tree in place.

        Returns:
            The original module without any LoRA wrappers.
        """
        return remove_lora(self, inplace=inplace)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def weight(self) -> Tensor:
        """Effective weight (base + LoRA contribution when enabled).

        Raises:
            AttributeError: If the base module has no ``weight`` attribute.
        """
        if not hasattr(self.module, "weight"):
            raise AttributeError("Base module has no 'weight' attribute")
        base_module = cast(Any, self.module)
        if self._enabled and self.lora_module is not None:
            return base_module.weight + self.scale * self.lora_module.weight
        return base_module.weight

    @property
    def bias(self) -> Tensor | None:
        """Base module bias (LoRA does not modify bias)."""
        base_module = cast(Any, self.module)
        if not hasattr(base_module, "bias"):
            return None
        return base_module.bias

    def __repr__(self) -> str:
        """Return a multiline string representation of this wrapper."""
        mod_repr = repr(self.module)
        lora_repr = repr(self.lora_module) if self.lora_module is not None else "None"
        return (
            f"LoRA(\n"
            f"  (module): {mod_repr}\n"
            f"  (lora_module): {lora_repr}\n"
            f"  scale={self.scale}, enabled={self._enabled}\n"
            f")"
        )


# =====================================================================
# Free functions
# =====================================================================


def enable_lora[ModuleType: nn.Module](module: ModuleType | LoRA[ModuleType]) -> None:
    """Recursively enable LoRA across a module tree.

    Args:
        module: A module (possibly containing ``LoRA`` wrappers).
    """
    for child in module.children():
        enable_lora(child)
    if isinstance(module, LoRA):
        module.enabled = True


def disable_lora[ModuleType: nn.Module](module: ModuleType | LoRA[ModuleType]) -> None:
    """Recursively disable LoRA across a module tree.

    Args:
        module: A module (possibly containing ``LoRA`` wrappers).
    """
    for child in module.children():
        disable_lora(child)
    if isinstance(module, LoRA):
        module.enabled = False


def merge_lora[ModuleType: nn.Module](
    module: ModuleType | LoRA[ModuleType],
    inplace: bool = False,
) -> ModuleType:
    """Recursively merge LoRA weights into base modules.

    After merging, the returned model has the same type and architecture
    as the original (pre-LoRA) model, but with updated weights.

    Args:
        module: A module tree (possibly containing ``LoRA`` wrappers).
        inplace: Whether to modify weights in place.

    Returns:
        The module tree with LoRA weights folded in and wrappers removed.
    """
    out: nn.Module = module if inplace else deepcopy(module)
    for name, child in out.named_children():
        out._modules[name] = merge_lora(child, inplace=inplace)

    if isinstance(out, LoRA):
        if out.lora_module is None:
            out._restore_base_requires_grad()
            return out.module
        merged = out.lora_module.merge(out.module, inplace=inplace, scale=out.scale)
        out.module = merged
        out._restore_base_requires_grad()
        return cast(ModuleType, merged)
    return cast(ModuleType, out)


def remove_lora[ModuleType: nn.Module](
    module: ModuleType | LoRA[ModuleType],
    inplace: bool = False,
) -> ModuleType:
    """Recursively strip LoRA wrappers without merging weights.

    The original (frozen) weights are returned unchanged.

    Args:
        module: A module tree (possibly containing ``LoRA`` wrappers).
        inplace: Whether to modify the tree in place.

    Returns:
        The original module tree with all ``LoRA`` wrappers removed.
    """
    out: nn.Module = module if inplace else deepcopy(module)
    for name, child in out.named_children():
        out._modules[name] = remove_lora(child, inplace=inplace)

    if isinstance(out, LoRA):
        out._restore_base_requires_grad()
        return cast(ModuleType, out.module)
    return cast(ModuleType, out)
