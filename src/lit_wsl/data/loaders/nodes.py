from collections.abc import Sized
from typing import cast

import torch.utils.data as torch_data
import torchdata.nodes as tn

from lit_wsl.data.loaders.config import DataLoaderConfig
from lit_wsl.data.loaders.map_and_collate import MapAndCollate


def create_nodes_dataloader(
    dataset: torch_data.Dataset,
    config: DataLoaderConfig | None = None,
) -> tn.Loader:
    config = config or DataLoaderConfig()

    if config.batch_sampler is not None:
        if isinstance(config.batch_sampler, torch_data.Sampler):
            node = tn.SamplerWrapper(config.batch_sampler)
        else:
            node = tn.IterableWrapper(config.batch_sampler)
    else:
        if config.sampler is not None:
            if isinstance(config.sampler, torch_data.Sampler):
                node = tn.SamplerWrapper(config.sampler)
            else:
                node = tn.IterableWrapper(config.sampler)
        elif config.shuffle:
            sampler = torch_data.RandomSampler(cast(Sized, dataset))
            node = tn.SamplerWrapper(sampler)
        else:
            sampler = torch_data.SequentialSampler(cast(Sized, dataset))
            node = tn.SamplerWrapper(sampler)

        node = tn.Batcher(node, batch_size=config.batch_size, drop_last=config.drop_last)

    map_and_collate = MapAndCollate(dataset, config.collate_fn)
    if config.num_workers > 0:
        node = tn.ParallelMapper(
            node,
            map_fn=map_and_collate,
            num_workers=config.num_workers,
            method=config.node_method,
            in_order=True,
        )
    else:
        node = tn.Mapper(node, map_fn=map_and_collate)

    if config.pin_memory:
        node = tn.PinMemory(node)

    prefetch_factor = config.prefetch_factor
    if prefetch_factor is None:
        prefetch_factor = 1 if config.num_workers == 0 else config.num_workers * 2
    if prefetch_factor > 0:
        node = tn.Prefetcher(node, prefetch_factor=prefetch_factor)

    return tn.Loader(node)
