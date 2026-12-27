from collections.abc import Callable
from typing import Literal

from torch.utils.data import Dataset

from lit_wsl.data.datamodule import BaseDataModule
from lit_wsl.training.stages import Stage


class DummyDataModule(BaseDataModule):
    def __init__(
        self,
        get_dataset: Callable[[Stage], Dataset],
        batch_size: int = 2,
        drop_last: bool = False,
        pin_memory: bool = False,
        shuffle: bool | None = None,
        num_workers: int | None = None,
        collate_fn: Callable | None = None,
        loader_backend: Literal["torch", "stateful", "nodes"] = "stateful",
    ):
        super().__init__(
            get_dataset=get_dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            pin_memory=pin_memory,
            shuffle=shuffle,
            num_workers=num_workers or 0,
            collate_fn=collate_fn,
            loader_backend=loader_backend,
        )
