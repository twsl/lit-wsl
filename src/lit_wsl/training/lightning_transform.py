from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

import torch

from lit_wsl.training.transforms.protocols.data_transform_fn import DataTransformFn
from lit_wsl.training.transforms.transform_placement_resolver import (
    DeviceTransformSplit,
    TransformPlacementResolver,
)
from lit_wsl.utils.batch import move_batch_to_device

_UNSET = object()


class LightningTransform[InputT, IntermediateT, OutputT]:
    """Adapt a typed transform pipeline to Lightning batch-transfer hooks.

    The wrapper owns transform splitting, phase execution, split caching, and
    nested batch transfer configuration. It does not execute the pipeline during
    construction.

    Args:
        transform: Callable or composed pipeline to adapt.
        strict: Raise for mixed device placement instead of keeping the full pipeline post-transfer.
        fallback_device: Device used for plain callables and transforms without
            an explicit preferred device.
        transfer_fn: Optional batch-transfer override receiving batch, device,
            and dataloader index.

    Attributes:
        transform: Original or normalized transform pipeline.
        strict: Active strict-placement setting.
        fallback_device: Active fallback device.

    Example:
        >>> wrapper = LightningTransform(resize_transform)
        >>> prepared = wrapper.on_before_batch_transfer(batch, 0)
    """

    def __init__(
        self,
        transforms: DataTransformFn[InputT, OutputT] | Sequence[DataTransformFn[Any, Any]] | None,
        *,
        module: bool = False,
        strict: bool = True,
        fallback_device: torch.device | str = "cpu",
        transfer_fn: Callable[[Any, torch.device, int], Any] | None = None,
    ) -> None:
        """Initialize wrapper for a configured transform pipeline.

        Args:
            transforms: One transform or ordered transform sequence.
            module: Compose sequences as registered `torch.nn.Module` children.
            strict: Raise for mixed device placement instead of keeping the full pipeline post-transfer.
            fallback_device: Device used for callables without placement metadata.
            transfer_fn: Optional custom batch-transfer callback.

        Raises:
            TypeError: If a transform or ``transfer_fn`` is not callable.
        """
        if transfer_fn is not None and not callable(transfer_fn):
            raise TypeError("transfer_fn must be callable or None")
        normalized = TransformPlacementResolver.normalize(transforms, module=module)
        self.transform = cast(DataTransformFn[InputT, OutputT], normalized)
        self.strict = strict
        self.fallback_device = torch.device(fallback_device)
        self.transfer_fn = transfer_fn
        self._split = TransformPlacementResolver.split(
            self.transform,
            strict=self.strict,
            fallback_device=self.fallback_device,
        )

    def __call__(self, data: InputT) -> OutputT:
        """Apply complete transform pipeline to data.

        Args:
            data: Input data or batch representation.

        Returns:
            Pipeline output.
        """
        return self.transform(data)

    @property
    def split(self) -> DeviceTransformSplit[InputT, IntermediateT, OutputT]:
        """Return the transform pipeline split across batch transfer.

        Returns:
            Immutable split containing optional pre/post phases.
        """
        return cast(DeviceTransformSplit[InputT, IntermediateT, OutputT], self._split)

    def configure(
        self,
        *,
        strict: bool | None = None,
        fallback_device: torch.device | str | None = None,
        transfer_fn: Callable[[Any, torch.device, int], Any] | None | object = _UNSET,
    ) -> None:
        """Update wrapper configuration and invalidate cached split if needed.

        Args:
            strict: Optional strict-placement replacement.
            fallback_device: Optional fallback device replacement.
            transfer_fn: Optional custom batch-transfer callback replacement.
        """
        new_strict = strict if strict is not None else self.strict
        new_fallback = torch.device(fallback_device) if fallback_device is not None else self.fallback_device

        self.strict = new_strict
        self.fallback_device = new_fallback
        self._split = TransformPlacementResolver.split(
            self.transform,
            strict=self.strict,
            fallback_device=self.fallback_device,
        )
        if transfer_fn is not _UNSET:
            if transfer_fn is not None and not callable(transfer_fn):
                raise TypeError("transfer_fn must be callable or None")
            self.transfer_fn = cast(Callable[[Any, torch.device, int], Any] | None, transfer_fn)

    def apply(self, data: Any, phase: Literal["before", "after"] | None = None) -> Any:
        """Apply one or both transfer phases.

        Args:
            data: Data entering the requested transform phase.
            phase: `before`, `after`, or `None` to apply both phases in order.

        Returns:
            Data after applying the requested phase(s), or unchanged data when
            pipeline has no transform for a requested phase.

        Raises:
            ValueError: If phase is neither `before` nor `after` nor `None`.
        """
        if phase is None:
            data = self.apply(data, "before")
            return self.apply(data, "after")
        if phase == "before":
            transform = self.split.before
        elif phase == "after":
            transform = self.split.after
        else:
            raise ValueError(f"Unknown transform phase: {phase}")
        return transform(data) if transform is not None else data

    def on_before_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply the pre-transfer transform phase.

        Args:
            batch: Batch representation returned by the dataloader.
            dataloader_idx: Index of the active dataloader.

        Returns:
            Batch representation passed into Lightning device transfer.
        """
        return self.apply(batch, "before")

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply the post-transfer transform phase.

        Args:
            batch: Batch representation moved onto the target device.
            dataloader_idx: Index of the active dataloader.

        Returns:
            Batch representation passed to the Lightning step method.
        """
        return self.apply(batch, "after")

    def transfer_batch_to_device(
        self,
        batch: Any,
        device: torch.device,
        dataloader_idx: int,
    ) -> Any:
        """Transfer a nested batch using wrapper or Lightning defaults.

        Args:
            batch: Batch representation to move.
            device: Target torch device.
            dataloader_idx: Index of the active dataloader.

        Returns:
            Batch representation moved onto the target device.
        """
        return move_batch_to_device(batch, device, dataloader_idx, self.transfer_fn)
