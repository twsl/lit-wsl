"""Representation extraction and temporary training-mode utilities."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

from torch import Tensor, nn


def extract_representation(output: Any) -> Tensor:
    """Extract a tensor representation from common model outputs.

    Args:
        output: Direct tensor, mapping, tuple, or list model output.

    Returns:
        Extracted tensor representation.

    Raises:
        TypeError: If no tensor representation can be extracted.
    """
    if isinstance(output, Tensor):
        return output
    if isinstance(output, Mapping):
        for key in ("representation", "features", "embedding", "output"):
            value = output.get(key)
            if isinstance(value, Tensor):
                return value
    if isinstance(output, (tuple, list)):
        tensors = [item for item in output if isinstance(item, Tensor)]
        if tensors:
            return tensors[-1]
    raise TypeError(f"cannot extract tensor representation from model output type: {type(output)!r}")


@contextmanager
def set_pretraining(module: nn.Module, mode: bool) -> Generator[nn.Module, None, None]:
    """Temporarily set module training mode and restore it on exit.

    Args:
        module: Module whose training mode should be changed.
        mode: Training mode to apply inside the context.

    Yields:
        Module in the requested training mode.
    """
    original_mode = module.training
    try:
        module.train(mode)
        yield module
    finally:
        module.train(original_mode)
