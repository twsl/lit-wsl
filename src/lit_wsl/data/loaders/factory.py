from typing import Any, cast

from torch.utils.data import DataLoader, Dataset
from torchdata.stateful_dataloader import StatefulDataLoader

from lit_wsl.data.loaders.config import DataLoaderConfig

LoaderType = type[DataLoader]


def create_dataloader(
    dataset: Dataset,
    dataloader_type: LoaderType = StatefulDataLoader,
    config: DataLoaderConfig | None = None,
) -> DataLoader:
    config = config or DataLoaderConfig()

    kwargs: dict[str, Any] = {
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory,
        "collate_fn": config.collate_fn,
    }

    if config.num_workers > 0:
        kwargs["persistent_workers"] = True if config.persistent_workers is None else config.persistent_workers
        if config.prefetch_factor is not None:
            kwargs["prefetch_factor"] = config.prefetch_factor

    if config.batch_sampler is not None:
        kwargs["batch_sampler"] = config.batch_sampler
    else:
        kwargs.update(
            {
                "batch_size": config.batch_size,
                "drop_last": config.drop_last,
                "shuffle": config.shuffle,
            }
        )
        if config.sampler is not None:
            kwargs["sampler"] = config.sampler
            kwargs["shuffle"] = None

    if issubclass(dataloader_type, StatefulDataLoader):
        kwargs["snapshot_every_n_steps"] = config.snapshot_every_n_steps

    return dataloader_type(dataset, **kwargs)


def create_torch_dataloader(
    dataset: Dataset,
    config: DataLoaderConfig | None = None,
) -> DataLoader:
    return create_dataloader(dataset, DataLoader, config)


def create_stateful_dataloader(
    dataset: Dataset,
    config: DataLoaderConfig | None = None,
) -> StatefulDataLoader:
    return cast(StatefulDataLoader, create_dataloader(dataset, StatefulDataLoader, config))
