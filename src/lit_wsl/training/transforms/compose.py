from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast, overload

import torch
from torch.nn import Module, ModuleList

from lit_wsl.training.transforms.data_transform_module import DataTransformModule
from lit_wsl.training.transforms.protocols.data_transform_fn import DataTransformFn


class Compose[InputT, OutputT]:
    """Compose heterogeneous data transforms in order."""

    def __init__(self, transforms: Sequence[DataTransformFn[Any, Any]]) -> None:
        if not transforms:
            raise ValueError("At least one transform is required.")
        self.transforms = tuple(transforms)

    def __call__(self, data: InputT) -> OutputT:
        result: Any = data
        for transform in self.transforms:
            result = transform(result)
        return cast(OutputT, result)

    def then[NextT](self, transform: DataTransformFn[OutputT, NextT]) -> Compose[InputT, NextT]:
        """Return a typed pipeline with one additional transform."""
        return Compose((*self.transforms, transform))

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for transform in self.transforms:
            format_string += "\n"
            format_string += f"    {transform}"
        format_string += "\n)"
        return format_string


class ModuleCompose[InputT, OutputT](DataTransformModule[InputT, OutputT]):
    """Compose module transforms while registering children with PyTorch."""

    def __init__(
        self,
        transforms: Sequence[DataTransformFn[Any, Any]],
        preferred_device: torch.device | str | None = None,
    ) -> None:
        if not transforms:
            raise ValueError("At least one transform is required.")
        if not all(isinstance(transform, Module) for transform in transforms):
            raise TypeError("ModuleCompose accepts only nn.Module transforms.")
        super().__init__(preferred_device)
        self.transforms = ModuleList(cast(Sequence[Module], transforms))

    def forward(self, data: InputT) -> OutputT:
        result: Any = data
        for transform in self.transforms:
            result = transform(result)
        return cast(OutputT, result)

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for transform in self.transforms:
            format_string += "\n"
            format_string += f"    {transform}"
        format_string += "\n)"
        return format_string


@overload
def compose[InputT, OutputT](first: DataTransformFn[InputT, OutputT]) -> Compose[InputT, OutputT]: ...


@overload
def compose[InputT, IntermediateT, OutputT](
    first: DataTransformFn[InputT, IntermediateT],
    second: DataTransformFn[IntermediateT, OutputT],
) -> Compose[InputT, OutputT]: ...


@overload
def compose[InputT, IntermediateAT, IntermediateBT, OutputT](
    first: DataTransformFn[InputT, IntermediateAT],
    second: DataTransformFn[IntermediateAT, IntermediateBT],
    third: DataTransformFn[IntermediateBT, OutputT],
) -> Compose[InputT, OutputT]: ...


def compose(*transforms: DataTransformFn[Any, Any]) -> Compose[Any, Any]:
    """Compose transforms while retaining intermediate types for common arities."""
    if not transforms:
        raise ValueError("At least one transform is required.")
    return Compose(transforms)
