from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch.nn import Module

from lit_wsl.training.transforms.compose import Compose, ModuleCompose
from lit_wsl.training.transforms.protocols.data_transform_fn import DataTransformFn
from lit_wsl.training.transforms.protocols.device_aware_transform import DeviceAwareTransform
from lit_wsl.utils.logger import get_logger


@dataclass(frozen=True)
class DeviceTransformSplit[InputT, IntermediateT, OutputT]:
    """Before-transfer and after-transfer transform phases."""

    before: DataTransformFn[InputT, IntermediateT] | None
    after: DataTransformFn[IntermediateT, OutputT] | None


class TransformPlacementResolver:
    """Normalize and split transform pipelines by device placement."""

    @staticmethod
    def normalize(
        transforms: DataTransformFn[Any, Any] | Sequence[DataTransformFn[Any, Any]] | None,
        *,
        module: bool,
    ) -> DataTransformFn[Any, Any]:
        if transforms is None:
            raise TypeError("Transform must be callable.")

        transform_list = [transforms] if callable(transforms) else list(transforms)
        if not transform_list:
            raise ValueError("At least one transform is required.")
        if not all(callable(transform) for transform in transform_list):
            raise TypeError("All transforms must be callable.")

        if len(transform_list) == 1:
            return transform_list[0]
        if module:
            if not all(isinstance(transform, Module) for transform in transform_list):
                raise TypeError("Module mode requires every transform to be a torch.nn.Module.")
            return ModuleCompose[Any, Any](transform_list)
        return Compose[Any, Any](transform_list)

    @staticmethod
    def split[InputT, OutputT](
        transform: DataTransformFn[InputT, OutputT],
        *,
        strict: bool,
        fallback_device: torch.device,
    ) -> DeviceTransformSplit[InputT, Any, OutputT]:
        module_pipeline, transforms = TransformPlacementResolver._flatten(transform)

        devices = [TransformPlacementResolver._preferred_device(item) or fallback_device for item in transforms]

        phases = [device.type == "cpu" for device in devices]

        first_after = next((index for index, before in enumerate(phases) if not before), None)
        inversion = first_after is not None and any(phases[first_after + 1 :])
        if inversion:
            if strict:
                raise ValueError("Post-transfer transform cannot be followed by a pre-transfer transform.")
            get_logger(__name__).warning(
                "Mixed device placement cannot be split without reordering; keeping the complete pipeline in one phase."
            )
            return DeviceTransformSplit(before=None, after=cast(DataTransformFn[Any, OutputT], transform))

        before = TransformPlacementResolver._compose_phase(
            [item for item, before in zip(transforms, phases, strict=True) if before],
            module_pipeline,
        )
        after = TransformPlacementResolver._compose_phase(
            [item for item, before in zip(transforms, phases, strict=True) if not before],
            module_pipeline,
        )
        return DeviceTransformSplit(before=before, after=after)

    @staticmethod
    def _flatten(transform: DataTransformFn[Any, Any]) -> tuple[bool, list[DataTransformFn[Any, Any]]]:
        if isinstance(transform, (Compose, ModuleCompose)):
            flattened: list[DataTransformFn[Any, Any]] = []
            module_pipeline = isinstance(transform, ModuleCompose)
            for child in transform.transforms:
                child_is_module, child_transforms = TransformPlacementResolver._flatten(child)
                module_pipeline = module_pipeline or child_is_module or isinstance(child, Module)
                flattened.extend(child_transforms)
            return module_pipeline, flattened
        return False, [transform]

    @staticmethod
    def _preferred_device(transform: DataTransformFn[Any, Any]) -> torch.device | None:
        if isinstance(transform, DeviceAwareTransform):
            preferred = transform.preferred_device
            return torch.device(preferred) if preferred is not None else None
        return None

    @staticmethod
    def _compose_phase(
        transforms: list[DataTransformFn[Any, Any]],
        module_pipeline: bool,
    ) -> DataTransformFn[Any, Any] | None:
        if not transforms:
            return None
        if len(transforms) == 1:
            return transforms[0]
        if module_pipeline and all(isinstance(transform, Module) for transform in transforms):
            return ModuleCompose[Any, Any](transforms)
        return Compose[Any, Any](transforms)
