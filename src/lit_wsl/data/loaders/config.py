from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from torch.utils.data import Sampler


@dataclass(slots=True)
class DataLoaderConfig:
    batch_size: int = 1
    drop_last: bool = False
    pin_memory: bool = False
    shuffle: bool | None = None
    num_workers: int = 0
    collate_fn: Callable | None = None
    sampler: Sampler | Iterable | None = None
    batch_sampler: Sampler | Iterable | None = None
    snapshot_every_n_steps: int = 1
    prefetch_factor: int | None = None
    persistent_workers: bool | None = None
    node_method: Literal["thread", "process"] = "thread"
