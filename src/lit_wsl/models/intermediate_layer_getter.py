from collections import OrderedDict
from collections.abc import Callable
import functools
from typing import Any

from torch import nn


def rgetattr(obj: Any, attr: str, *args: Any) -> Any:
    def _getattr(current: Any, name: str) -> Any:
        return getattr(current, name, *args)

    return functools.reduce(_getattr, [obj] + attr.split("."))


# from https://github.com/avishkarsaha/translating-images-into-maps/blob/a6b96425efb97b41f62c58b72c261602c31f2d39/src/model/intermediate_layer_getter.py
class IntermediateLayerGetter:
    def __init__(self, model: nn.Module, return_layers: dict[str, str], keep_output: bool = True) -> None:
        """Wraps a Pytorch module to get intermediate values.

        Arguments:
            model: The Pytorch module to call
            return_layers: Dictionary with the selected submodules to return.
                Format: {[current_module_name]: [desired_output_name]}.
                current_module_name can be nested, e.g. submodule1.submodule2.submodule3.
            keep_output: If True model_output contains the final model's output

        Returns:
            (mid_outputs {OrderedDict}, model_output {any}) -- mid_outputs keys are
            your desired_output_name (s) and their values are the returned tensors
            of those submodules (OrderedDict([(desired_output_name,tensor(...)), ...).
            See keep_output argument for model_output description.
            In case a submodule is called more than one time, all it's outputs are
            stored in a list.
        """
        self._model = model
        self.return_layers = return_layers
        self.keep_output = keep_output

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[OrderedDict[str, Any], Any | None]:
        ret: OrderedDict[str, Any] = OrderedDict()
        call_counts: dict[str, int] = {}
        handles = []

        for name, new_name in self.return_layers.items():
            try:
                layer = self._resolve_module(name)
                handle = layer.register_forward_hook(self._make_hook(new_name, ret, call_counts))
            except AttributeError as error:
                for registered_handle in handles:
                    registered_handle.remove()
                raise AttributeError(f"Module {name} not found") from error
            except Exception:
                for registered_handle in handles:
                    registered_handle.remove()
                raise
            handles.append(handle)

        try:
            model_output = self._model(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()

        return ret, model_output if self.keep_output else None

    def _resolve_module(self, name: str) -> nn.Module:
        return rgetattr(self._model, name)

    @staticmethod
    def _make_hook(
        new_name: str,
        ret: OrderedDict[str, Any],
        call_counts: dict[str, int],
    ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def hook(module: nn.Module, input: Any, output: Any) -> None:
            call_counts[new_name] = call_counts.get(new_name, 0) + 1
            count = call_counts[new_name]

            if count == 1:
                ret[new_name] = output
            elif count == 2:
                ret[new_name] = [ret[new_name], output]
            else:
                ret[new_name].append(output)

        return hook
