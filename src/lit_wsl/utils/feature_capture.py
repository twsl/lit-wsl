from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import functools
from typing import Any, Literal, Self
from weakref import WeakKeyDictionary

from torch import nn
from torch.utils.hooks import RemovableHandle

CallSelection = Literal["all", "first", "last"]


@dataclass(frozen=True, slots=True)
class FeatureRef:
    """Select one model output or intermediate module output.

    Args:
        name: Stable alias for the captured feature.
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


def rgetattr(obj: Any, attr: str, *args: Any) -> Any:
    """Resolve a dotted attribute path on an object."""

    def _getattr(current: Any, name: str) -> Any:
        return getattr(current, name, *args)

    return functools.reduce(_getattr, [obj] + attr.split("."))


class FeatureCapture:
    """Capture configured final and intermediate outputs during one model call."""

    def __init__(self, features: Sequence[FeatureRef] = ()) -> None:
        if not all(isinstance(feature, FeatureRef) for feature in features):
            raise TypeError("features entries must be FeatureRef instances")
        names = [feature.name for feature in features]
        if len(names) != len(set(names)):
            raise ValueError("feature names must be unique")
        self.features = tuple(features)
        self._hook_features = tuple(feature for feature in self.features if feature.module_path != ".")
        self._resolved_cache: WeakKeyDictionary[nn.Module, tuple[tuple[str, nn.Module], ...]] = WeakKeyDictionary()

    @classmethod
    def from_layers(cls, return_layers: Mapping[str, str]) -> Self:
        """Build a capture from a ``{module_path: output_name}`` mapping."""
        if not isinstance(return_layers, Mapping):
            raise TypeError("return_layers must be a mapping")
        return cls(tuple(FeatureRef(name=name, module_path=module_path) for module_path, name in return_layers.items()))

    def _get_resolved_modules(self, model: nn.Module) -> tuple[tuple[str, nn.Module], ...]:
        cached = self._resolved_cache.get(model)
        if cached is not None:
            return cached
        resolved = tuple((feature.name, self._resolve_module(model, feature)) for feature in self._hook_features)
        self._resolved_cache[model] = resolved
        return resolved

    def invoke(self, model: nn.Module, invocation: Callable[[nn.Module], Any]) -> tuple[Mapping[str, Any], Any]:
        """Run a custom model invocation and return captured features plus its final output."""
        if not self.features:
            return {}, invocation(model)

        if not self._hook_features:
            output = invocation(model)
            selected = {feature.name: self._select(feature, [], output) for feature in self.features}
            return selected, output

        occurrences: dict[str, list[Any]] = {feature.name: [] for feature in self._hook_features}
        handles: list[RemovableHandle] = []

        try:
            for name, module in self._get_resolved_modules(model):
                handles.append(module.register_forward_hook(self._make_hook(name, occurrences)))

            output = invocation(model)
        finally:
            for handle in handles:
                handle.remove()

        selected = {
            feature.name: self._select(feature, occurrences.get(feature.name, []), output) for feature in self.features
        }
        return selected, output

    def __call__(self, model: nn.Module, *args: Any, **kwargs: Any) -> tuple[Mapping[str, Any], Any]:
        """Invoke a model once with arguments and return captured features plus its final output."""
        return self.invoke(model, lambda current_model: current_model(*args, **kwargs))

    @staticmethod
    def _resolve_module(model: nn.Module, feature: FeatureRef) -> nn.Module:
        try:
            module = rgetattr(model, feature.module_path)
        except AttributeError as error:
            raise AttributeError(f"Feature {feature.name!r} module {feature.module_path!r} was not found") from error
        if not isinstance(module, nn.Module):
            raise TypeError(f"Feature {feature.name!r} path {feature.module_path!r} is not a torch.nn.Module")
        return module

    @staticmethod
    def _make_hook(name: str, occurrences: dict[str, list[Any]]) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            del module, inputs
            occurrences[name].append(output)

        return hook

    @staticmethod
    def _select(feature: FeatureRef, calls: list[Any], output: Any) -> Any:
        if feature.module_path == ".":
            selected = output
        elif not calls:
            raise RuntimeError(f"Feature {feature.name!r} module was not called")
        elif feature.call_selection == "first":
            selected = calls[0]
        elif feature.call_selection == "last":
            selected = calls[-1]
        else:
            selected = calls[0] if len(calls) == 1 else list(calls)

        return feature.extractor(selected) if feature.extractor is not None else selected
