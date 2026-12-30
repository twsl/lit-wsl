from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, Literal

from lightning import LightningDataModule
from torch.utils.data import Dataset, Sampler

from lit_wsl.data.loaders.config import DataLoaderConfig
from lit_wsl.data.loaders.factory import (
    create_stateful_dataloader,
    create_torch_dataloader,
)
from lit_wsl.data.loaders.nodes import create_nodes_dataloader
from lit_wsl.training.stages import Stage
from lit_wsl.utils.batch import move_batch_to_device


class BaseDataModule(LightningDataModule):
    def __init__(
        self,
        get_dataset: Callable[[Stage], Dataset],
        batch_size: int = 2,
        drop_last: bool = False,
        pin_memory: bool = False,
        shuffle: bool | None = None,
        num_workers: int = 0,
        collate_fn: Callable | None = None,
        sampler: Sampler | Iterable | None = None,
        batch_sampler: Sampler | Iterable | None = None,
        loader_backend: Literal["torch", "stateful", "nodes"] = "stateful",
        snapshot_every_n_steps: int = 1,
        prefetch_factor: int | None = None,
        persistent_workers: bool | None = None,
        node_method: Literal["thread", "process"] = "thread",
    ) -> None:
        super().__init__()
        self.get_dataset = get_dataset
        self.loader_backend = loader_backend
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.pin_memory = pin_memory
        self.collate_fn = collate_fn
        self.num_workers = num_workers
        self.config = DataLoaderConfig(
            batch_size=batch_size,
            drop_last=drop_last,
            pin_memory=pin_memory,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            sampler=sampler,
            batch_sampler=batch_sampler,
            snapshot_every_n_steps=snapshot_every_n_steps,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            node_method=node_method,
        )

        self._train_ds: Dataset | None = None
        self._val_ds: Dataset | None = None
        self._test_ds: Dataset | None = None
        self._predict_ds: Dataset | None = None

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | Stage | None = None) -> None:
        del stage

    @property
    def train_dataset(self) -> Dataset:
        if self._train_ds is None:
            self._train_ds = self.get_dataset(Stage.Training)
        return self._train_ds

    @property
    def val_dataset(self) -> Dataset:
        if self._val_ds is None:
            self._val_ds = self.get_dataset(Stage.Validating)
        return self._val_ds

    @property
    def test_dataset(self) -> Dataset:
        if self._test_ds is None:
            self._test_ds = self.get_dataset(Stage.Testing)
        return self._test_ds

    @property
    def predict_dataset(self) -> Dataset:
        if self._predict_ds is None:
            self._predict_ds = self.get_dataset(Stage.Predicting)
        return self._predict_ds

    def get_dataloader(
        self,
        dataset: Dataset,
        sampler: Sampler | Iterable | None = None,
        collate_fn: Callable | None = None,
        stage: Stage | None = None,
    ) -> Any:
        if stage is None:
            stage = getattr(dataset, "stage", Stage.Training)

        config_sampler = sampler if sampler is not None else self.config.sampler
        config_collate = collate_fn if collate_fn is not None else self.config.collate_fn
        shuffle = self.config.shuffle
        if shuffle is None:
            shuffle = stage is Stage.Training

        config = replace(
            self.config,
            sampler=config_sampler,
            collate_fn=config_collate,
            shuffle=shuffle,
        )
        if self.loader_backend == "nodes":
            return create_nodes_dataloader(dataset, config)
        if self.loader_backend == "torch":
            return create_torch_dataloader(dataset, config)
        return create_stateful_dataloader(dataset, config)

    def train_dataloader(self) -> Any:
        return self.get_dataloader(self.train_dataset, stage=Stage.Training)

    def val_dataloader(self) -> Any:
        return self.get_dataloader(self.val_dataset, stage=Stage.Validating)

    def test_dataloader(self) -> Any:
        return self.get_dataloader(self.test_dataset, stage=Stage.Testing)

    def predict_dataloader(self) -> Any:
        return self.get_dataloader(self.predict_dataset, stage=Stage.Predicting)

    def transfer_batch_to_device(self, batch: Any, device: Any, dataloader_idx: int = 0) -> Any:
        return move_batch_to_device(batch, device, dataloader_idx)
