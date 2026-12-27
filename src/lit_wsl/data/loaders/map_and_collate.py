from collections.abc import Callable, Sequence
from typing import Any

from torch.utils.data import default_collate


class MapAndCollate:
    def __init__(
        self,
        dataset: Any,
        collate_fn: Callable[[Sequence[Any]], Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.collate_fn = collate_fn or default_collate

    def __call__(self, batch_of_indices: Sequence[int]) -> Any:
        samples = [self.dataset[index] for index in batch_of_indices]
        return self.collate_fn(samples)
