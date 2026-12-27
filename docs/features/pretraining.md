# Pretraining Callback

`PretrainingCallback` runs one or more supervised pretraining stages before the normal training epoch range. Each stage can use a different `LightningDataModule`, temporarily replace a task head, adapt a raw batch, and compute its own scalar loss.

Use it when a model target should be pretrained through task-specific heads before the original training step takes control.

## Define a pretraining source

```python
import torch
from lightning import LightningDataModule, LightningModule
from torch import nn

from lit_wsl.callbacks.pretraining import (
    PretrainingCallback,
    PretrainingHead,
    PretrainingSource,
)


class Model(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.backbone = nn.Linear(4, 4)
        self.model.head = nn.Linear(4, 2)


source = PretrainingSource(
    name="classification",
    datamodule=LightningDataModule(),
    batch_adapter=lambda batch, device: (
        batch[0].to(device),
        batch[1].to(device),
    ),
    loss_fn=nn.functional.cross_entropy,
    heads=(
        PretrainingHead(
            name="classifier",
            target_module="backbone",
            replacement_target="head",
            head_factory=lambda width, device: nn.Linear(width, 2, device=device),
        ),
    ),
    epochs=2,
)

callback = PretrainingCallback([source])
```

Register the callback normally with Lightning:

```python
from lightning import Trainer

trainer = Trainer(callbacks=[callback])
trainer.fit(Model(), datamodule=main_datamodule)
```

`PretrainingCallback` requires the original fit data to be supplied as a `LightningDataModule`. Explicit `train_dataloaders` or `val_dataloaders` are rejected because Lightning does not expose a stable way for the callback to restore those loader instances after pretraining.

## How a source runs

Each source owns these inputs:

- `name`: unique source identifier used in scheduling and metrics.
- `datamodule`: data source active during the source epoch window.
- `batch_adapter`: converts a raw batch and target device into `(inputs, targets)`.
- `loss_fn`: receives logits and targets and must return one scalar tensor.
- `heads`: one or more `PretrainingHead` definitions.
- `epochs`: number of absolute training epochs assigned to the source.

The callback selects the first source during `setup("fit")` and switches sources at epoch boundaries. It temporarily swaps the target module's head, freezes the target when `freeze_target=True`, and infers head input width from the first representation unless `PretrainingHead.in_features` is set.

A representation may be:

- A tensor
- A tuple or list containing tensors
- A mapping with a `representation`, `features`, `embedding`, or `output` key

## Manual optimization

During pretraining, `PretrainingCallback` replaces the Lightning module's `training_step` and `validation_step` and disables automatic optimization. Each temporary head receives an internal AdamW optimizer. The callback passes returned losses, logits, and metrics to the model wrapper integration used by the original `shared_step` flow.

At completion, the callback restores the original step methods, heads, target parameter trainability, automatic optimization setting, and original datamodule when available.

## Multiple sources

```python
callback = PretrainingCallback(
    [classification_source, segmentation_source],
)
```

Source names must be unique. Their epoch counts form one contiguous schedule in declaration order. A later source replaces the active source at its first epoch and receives a fresh temporary-head state.

## Limitations

- Each selected source datamodule receives `setup("fit")` from the callback. Its `prepare_data()` must be completed before fitting when the source needs downloaded or otherwise precomputed data.
- `freeze_target=False` leaves target gradients enabled, but the internal optimizer contains only temporary-head parameters.
- Multiple heads sharing a backward graph can require retained graph management outside the callback.
- Callback state stores source position and inferred widths, not temporary-head weights or optimizer state.
- Every head must contain at least one trainable parameter, and every source loss must be scalar.

## Related APIs

- [Data Modules and Loaders](data_modules_and_loaders.md)
- [Base Lightning Module](base_lightning_module.md)
