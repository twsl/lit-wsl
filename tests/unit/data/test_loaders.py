import torch
from torch.utils.data import DataLoader, Dataset
from torchdata.stateful_dataloader import StatefulDataLoader

from lit_wsl.data.dummy import DummyDataModule, DummyDataset
from lit_wsl.data.loaders import (
    DataLoaderConfig,
    MapAndCollate,
    create_dataloader,
    create_nodes_dataloader,
    create_stateful_dataloader,
    create_torch_dataloader,
)
from lit_wsl.training.stages import Stage
from lit_wsl.utils.batch import compose_batch


class NestedDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        return {"input": torch.tensor([1.0]), "target": torch.tensor(1)}


def test_generic_factory_accepts_loader_type() -> None:
    dataset = NestedDataset()

    torch_loader = create_dataloader(dataset, DataLoader)
    stateful_loader = create_dataloader(dataset, StatefulDataLoader)

    assert isinstance(torch_loader, DataLoader)
    assert isinstance(stateful_loader, StatefulDataLoader)


def test_loader_shortcuts() -> None:
    dataset = NestedDataset()

    torch_loader = create_torch_dataloader(dataset)
    stateful_loader = create_stateful_dataloader(dataset)

    assert type(torch_loader) is DataLoader
    assert type(stateful_loader) is StatefulDataLoader


def test_stateful_dataloader_restores_mid_epoch_position() -> None:
    dataset = DummyDataset(Stage.Training, (2,), num_samples=5)
    loader = StatefulDataLoader(dataset, batch_size=2, shuffle=False)

    iterator = iter(loader)
    first = next(iterator)
    assert isinstance(first, list)
    assert first[0].shape == torch.Size([2, 2])

    state = loader.state_dict()
    loader.load_state_dict(state)

    remaining = list(loader)
    assert len(remaining) == 2
    assert remaining[0][0].shape == torch.Size([2, 2])
    assert remaining[1][0].shape == torch.Size([1, 2])


def test_nodes_dataloader_supports_drop_last_and_collation() -> None:
    dataset = NestedDataset()
    config = DataLoaderConfig(batch_size=3, drop_last=True, num_workers=0)
    loader = create_nodes_dataloader(dataset, config)

    batches = list(loader)
    assert len(batches) == 1
    assert batches[0]["input"].shape == torch.Size([3, 1])


def test_nodes_dataloader_state_dict_round_trip() -> None:
    dataset = DummyDataset(Stage.Training, (2,), num_samples=5)
    config = DataLoaderConfig(batch_size=2, shuffle=False)
    loader = create_nodes_dataloader(dataset, config)

    iterator = iter(loader)
    first = next(iterator)
    assert isinstance(first, list)
    assert first[0].shape == torch.Size([2, 2])
    state = loader.state_dict()

    loader.load_state_dict(state)
    remaining = list(loader)
    assert len(remaining) == 2


def test_map_and_collate_preserves_nested_schema() -> None:
    mapper = MapAndCollate(NestedDataset(), compose_batch)

    batch = mapper([0, 1])

    assert set(batch) == {"input", "target"}
    assert batch["input"].shape == torch.Size([2, 1])
    assert batch["target"].shape == torch.Size([2])


def test_dummy_datamodule_shuffles_only_training_by_default() -> None:
    data_module = DummyDataModule(
        get_dataset=lambda stage: DummyDataset(stage, (2,), num_samples=6),
    )

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()

    assert type(train_loader.sampler).__name__ == "RandomSampler"
    assert type(val_loader.sampler).__name__ == "SequentialSampler"


def test_dummy_datamodule_supports_all_loader_backends() -> None:
    for backend in ("torch", "stateful", "nodes"):
        data_module = DummyDataModule(
            get_dataset=lambda stage: DummyDataset(stage, (2,), num_samples=4),
            batch_size=2,
            shuffle=False,
            loader_backend=backend,
        )

        batches = list(data_module.train_dataloader())
        assert len(batches) == 2


def test_dummy_datamodule_defaults_to_stateful_loader() -> None:
    data_module = DummyDataModule(
        get_dataset=lambda stage: DummyDataset(stage, (2,), num_samples=4),
    )

    assert isinstance(data_module.train_dataloader(), StatefulDataLoader)


def test_datamodule_lazily_creates_stage_datasets() -> None:
    requested: list[Stage] = []

    def make_dataset(stage: Stage) -> DummyDataset:
        requested.append(stage)
        return DummyDataset(stage, (2,), num_samples=4)

    data_module = DummyDataModule(get_dataset=make_dataset)
    assert requested == []

    _ = data_module.train_dataloader()
    assert requested == [Stage.Training]


def test_dataloader_factory_enables_persistent_workers_and_prefetch_for_multiworker() -> None:
    dataset = NestedDataset()
    loader = create_torch_dataloader(
        dataset,
        DataLoaderConfig(batch_size=2, num_workers=2, prefetch_factor=3),
    )

    assert loader.persistent_workers is True
    assert loader.prefetch_factor == 3
