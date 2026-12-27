from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from torch.utils.data import default_collate

from lit_wsl.training.transforms.data_transform_module import DataTransformModule
from lit_wsl.utils.batch import compose_batch


class ToBatch[SampleT, BatchT](DataTransformModule[Sequence[SampleT], BatchT]):
    """Collate structurally matching samples into a caller-defined batch type."""

    def __init__(
        self,
        collate_fn: Callable[[Sequence[SampleT]], BatchT] | None = None,
        *,
        leaf_collate_fn: Callable[[list[Any]], Any] = default_collate,
        preferred_device: torch.device | str | None = "cpu",
    ) -> None:
        super().__init__(preferred_device)
        self.collate_fn = collate_fn
        self.leaf_collate_fn = leaf_collate_fn

    def forward(self, data: Sequence[SampleT]) -> BatchT:
        if not data:
            raise ValueError("Cannot create a batch from an empty sequence.")
        if self.collate_fn is not None:
            return self.collate_fn(data)
        return cast(BatchT, compose_batch(data, leaf_collate_fn=self.leaf_collate_fn))
