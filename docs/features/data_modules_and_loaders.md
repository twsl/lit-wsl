# Data Modules and Loaders

`lit_wsl.data` provides reusable Lightning datamodule scaffolding, test data, and loader factories for standard Torch, stateful, and TorchData node-based loading. Use it when dataloaders need consistent stage behavior and optional checkpointable loader state.

## Dummy data quick start

```python
from lit_wsl.data import DummyDataModule, DummyDataset
from lit_wsl.training import Stage


datamodule = DummyDataModule(
    get_dataset=lambda stage: DummyDataset(stage, (4,), num_samples=6),
    batch_size=2,
    loader_backend="stateful",
)

batch = next(iter(datamodule.train_dataloader()))
assert batch[0].shape == (2, 4)
```

`DummyDataset` emits random floating-point tensors in `[0, 1)` and returns a tuple. Supplying no shapes produces an empty tuple. It is intended for smoke tests such as model initialization, compilation, and one-batch training loops.

## Base data module

Subclass `BaseDataModule` when application datasets differ by stage:

```python
from lit_wsl.data import BaseDataModule
from lit_wsl.training import Stage


class TaskDataModule(BaseDataModule):
    def __init__(self) -> None:
        super().__init__(
            get_dataset=self.create_dataset,
            batch_size=32,
            loader_backend="torch",
        )

    def create_dataset(self, stage: Stage):
        return load_dataset_for_stage(stage)
```

`BaseDataModule` eagerly creates train, validation, test, and predict datasets during construction. `prepare_data()` and `setup()` are intentionally no-ops unless a subclass extends them.

## Loader selection

Choose a backend with `loader_backend`:

- `torch`: PyTorch `DataLoader`.
- `stateful`: TorchData `StatefulDataLoader` with loader state support.
- `nodes`: composable TorchData nodes for sampler, batcher, mapper, pinning, and prefetch stages.

Create a loader directly when a Lightning datamodule is unnecessary:

```python
from lit_wsl.data import DataLoaderConfig, create_dataloader

config = DataLoaderConfig(
    batch_size=16,
    shuffle=True,
    num_workers=4,
    drop_last=False,
    pin_memory=True,
)

loader = create_dataloader(dataset, config=config, backend="stateful")
```

Equivalent explicit factories are `create_torch_dataloader()`, `create_stateful_dataloader()`, and `create_nodes_dataloader()`.

## Stage defaults

Shuffle behavior defaults from the stage:

- Training: shuffled
- Validation: sequential
- Testing: sequential
- Prediction: sequential

A `sampler` overrides shuffle behavior. A `batch_sampler` owns batching and overrides `batch_size`, `drop_last`, and sampler-based batching configuration.

## Stateful checkpoints

Stateful loaders implement `state_dict()` and `load_state_dict()` so a paused dataloader can restore its position:

```python
state = loader.state_dict()
loader.load_state_dict(state)
```

`BaseDataModule` exposes the same pattern through its `state_dict()` and `load_state_dict()` methods for configured stateful loaders.

## Node-based processing

`create_nodes_dataloader()` builds a TorchData node graph. `node_method="functional"` or a wrapper method can be used for custom processing. The `prefetch_factor` applies to the node backend.

`MapAndCollate` is useful when samples need mapping before collation. It accepts a map function, a collation function, and an optional `batches_per_chunk` for chunked processing.

## Backend-specific options

- `snapshot_every_n_steps` is used only by the stateful backend.
- `prefetch_factor` is used only by the nodes backend.
- Standard Torch and stateful loaders currently ignore node-specific settings.
- Unknown `loader_backend` values are type-invalid but not runtime-validated; they fall through to the stateful factory.

## Related APIs

- [Transforms and Augmentations](transforms_and_augmentations.md)
- [Tensor and Vision Types](tensor_and_vision_types.md)
- [Model Tester](model_tester.md)
