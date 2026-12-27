from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

CallSelection = Literal["all", "first", "last"]


@dataclass(frozen=True, slots=True)
class FeatureRef:
    """Select one model output or intermediate module output.

    Args:
        name: Stable alias used by distillation losses.
        module_path: Dotted module path. Use ``.`` for final model output.
        extractor: Optional transformation from the raw module output to a feature.
        call_selection: Selection used when a module runs more than once.
    """

    name: str
    module_path: str = "."
    extractor: Callable[[Any], Any] | None = None
    call_selection: CallSelection = "all"

    def __post_init__(self) -> None:
        """Validate aliases and feature selectors."""
        if not self.name:
            raise ValueError("name must be a non-empty string")
        if not self.module_path:
            raise ValueError("module_path must be a non-empty string")
        if self.extractor is not None and not callable(self.extractor):
            raise TypeError("extractor must be callable")
        if self.call_selection not in {"all", "first", "last"}:
            raise ValueError("call_selection must be 'all', 'first', or 'last'")
