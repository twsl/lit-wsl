from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from torch import nn


@dataclass(frozen=True, slots=True)
class ModelInvocation:
    """Describe an arbitrary model call without coupling it to a batch shape.

    Args:
        args: Positional arguments passed to the model.
        kwargs: Keyword arguments passed to the model.
    """

    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Copy keyword arguments so later caller mutations do not alter a batch."""
        if not isinstance(self.args, tuple):
            raise TypeError("args must be a tuple")
        if not isinstance(self.kwargs, Mapping):
            raise TypeError("kwargs must be a mapping")
        object.__setattr__(self, "kwargs", dict(self.kwargs))

    def __call__(self, model: nn.Module) -> Any:
        """Invoke one PyTorch module with the stored arguments."""
        return model(*self.args, **self.kwargs)
