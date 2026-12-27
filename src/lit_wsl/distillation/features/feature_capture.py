from collections.abc import Callable, Mapping, Sequence
from typing import Any

from torch import nn
from torch.utils.hooks import RemovableHandle

from lit_wsl.distillation.features.feature_ref import FeatureRef
from lit_wsl.distillation.model_invocation import ModelInvocation
from lit_wsl.utils.intermediate_layer_getter import rgetattr


class FeatureCapture:
    """Capture configured final and intermediate outputs during one model call."""

    def __init__(self, features: Sequence[FeatureRef] = ()) -> None:
        if not all(isinstance(feature, FeatureRef) for feature in features):
            raise TypeError("features entries must be FeatureRef instances")
        names = [feature.name for feature in features]
        if len(names) != len(set(names)):
            raise ValueError("feature names must be unique")
        self.features = tuple(features)

    def __call__(self, model: nn.Module, invocation: ModelInvocation) -> tuple[Mapping[str, Any], Any]:
        """Invoke a model once and return selected features plus its final output."""
        occurrences: dict[str, list[Any]] = {feature.name: [] for feature in self.features}
        handles: list[RemovableHandle] = []

        try:
            for feature in self.features:
                if feature.module_path == ".":
                    continue
                module = self._resolve_module(model, feature)
                handles.append(module.register_forward_hook(self._make_hook(feature.name, occurrences)))

            output = invocation(model)
        finally:
            for handle in handles:
                handle.remove()

        selected = {feature.name: self._select(feature, occurrences[feature.name], output) for feature in self.features}
        return selected, output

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
