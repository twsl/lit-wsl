# Base Lightning Module

`BaseLightningModule` provides reusable model composition, loss wiring, metrics, optimizer configuration, callbacks, and pretrained-weight initialization for Lightning modules. Use it when several application models need the same training infrastructure but different architectures or task steps.

## Quick start

```python
import torch
from torch import nn

from lit_wsl.models import BaseLightningModule
from lit_wsl.training.params import LightningModuleBackpropParams

module = BaseLightningModule(
    model=nn.Linear(4, 2),
    loss_fn=nn.CrossEntropyLoss(),
    weight_init_type=None,
    backprop_params=LightningModuleBackpropParams(
        learning_rate=1e-2,
        optimizer=torch.optim.SGD,
        optimizer_params={},
        lr_scheduler=None,
        lr_scheduler_params=None,
    ),
)

inputs = torch.randn(3, 4)
targets = torch.tensor([0, 1, 0])
loss = module.loss_fn(module(inputs), targets)
optimizers, schedulers = module.configure_optimizers()
```

Supply both `model` and `loss_fn`, or subclass `BaseLightningModule` and override `create_model()` and `create_loss()`. A subclass still owns task-specific `training_step`, `validation_step`, and any other Lightning hooks required by the application.

## Weight initialization

Pretrained weights and regular initialization are mutually exclusive:

```python
from lit_wsl.models import BaseLightningModule

module = BaseLightningModule(
    model=model,
    loss_fn=loss_fn,
    weights=MyWeights.DEFAULT,
)
```

When `weights` is provided, `init_weights()` calls `get_state_dict()` and loads it into `model` with strict state-dict loading. Otherwise, `weight_init_type` controls initialization. Pass `None` to preserve weights initialized by the model constructor.

## Optimizer and scheduler configuration

`LightningModuleBackpropParams` controls optimization:

```python
from lit_wsl.training.params import LightningModuleBackpropParams

backprop_params = LightningModuleBackpropParams(
    learning_rate=1e-4,
    optimizer=torch.optim.AdamW,
    optimizer_params={"weight_decay": 0.01},
    lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
    lr_scheduler_params=lambda optimizer: {"T_0": 1024},
)
```

The base module deduplicates trainable parameters shared by `model` and `loss_fn`. `configure_optimizers()` raises `ValueError` when neither module owns trainable parameters and raises `TypeError` when configured factories do not return a PyTorch optimizer or scheduler.

## Metrics and callbacks

Pass task metrics with their constructor names:

```python
from torchmetrics.classification import MulticlassAccuracy

module = BaseLightningModule(
    model=model,
    loss_fn=loss_fn,
    metrics={"accuracy": MulticlassAccuracy(num_classes=2)},
)
```

The base creates separate training, validation, and test `MetricCollection` instances. It does not update or log metrics automatically; use the collection from the task-specific step. `log_loggable_dict()` filters tensors with more than one element before delegating to Lightning logging.

Callbacks supplied during construction are returned by `configure_callbacks()`:

```python
module = BaseLightningModule(
    model=model,
    loss_fn=loss_fn,
    callbacks=[callback],
)
```

## Current transform behavior

`BaseLightningModule` implements Lightning's `on_before_batch_transfer`, `transfer_batch_to_device`, and `on_after_batch_transfer` hooks. It resolves a transform wrapper for the active Lightning stage and applies the configured pre-transfer and post-transfer phases automatically during Trainer execution. Use [Transforms and Augmentations](transforms_and_augmentations.md) for placement rules and direct wrapper usage.

## Related APIs

- [Pretrained Weights](pretrained_weights.md)
- [Distillation](distillation.md)
- [Transforms and Augmentations](transforms_and_augmentations.md)
