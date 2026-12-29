# Staged Module Fine-Tuning

`StagedModuleFinetuning` freezes the full model, then applies epoch-bounded finetuning schedules to selected module trees. Unselected modules remain frozen. It can start schedules immediately before optimizer creation or use a warm-up period before schedule activation.

Use `StagedModuleFinetuning`, `ModuleFinetuningSchedule`, and `lit_wsl.callbacks.finetuning.staged`.

## Basic Setup

The optimizer must initially contain trainable parameters. Immediate mode makes schedules starting at epoch 0 trainable before `configure_optimizers`; every unselected module remains frozen. Delayed mode keeps scheduled modules available during warm-up:

```python
import torch
from lightning import LightningModule


class TaskModel(LightningModule):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def configure_optimizers(self) -> torch.optim.Optimizer:
        parameters = filter(lambda parameter: parameter.requires_grad, self.parameters())
        return torch.optim.SGD(parameters, lr=0.1)
```

## Strategy Start

`start_at_epoch=0` is immediate mode. The callback freezes the full model, then restores trainability for schedules eligible at epoch 0 before optimizer creation. Unselected modules remain frozen.

Set `start_at_epoch` to a later epoch for warm-up training. Before that boundary, selected parameters retain their original trainability and optimizer membership. Unselected parameters are frozen from the start. At the boundary, the callback freezes parameters not owned by an eligible stage.

Each schedule defines `start_at_epoch` and `stop_at_epoch`. Finetuning includes the start epoch and excludes the stop epoch. Use `stop_at_epoch=-1` to continue through the end of training. A schedule with `start_at_epoch=0` and `stop_at_epoch=0` has an empty window and never activates.

```python
callback = StagedModuleFinetuning(
    modules=[
        ModuleFinetuningSchedule(
            name="shared-stage",
            target_modules=[r"^neck$", r"^detection_head$", r"^classification_head$"],
            start_at_epoch=10,
        ),
    ],
    start_at_epoch=5,
)
```

This keeps the scheduled modules in warm-up through epochs 0 through 4, freezes the full model at epoch 5, then starts finetuning the modules at epoch 10. A schedule with `start_at_epoch=5` starts when the strategy starts at epoch 5.

All epoch values are absolute training epochs. `start_at_epoch` does not offset schedule epochs. Delayed strategy state is checkpointed, so resume at or after the boundary applies freezing before restoring the active stage.

## Separate Head Schedules

Schedules with the same start and stop epochs form one stage. Each schedule keeps its own learning rate.

```python
from lit_wsl.callbacks import StagedModuleFinetuning, ModuleFinetuningSchedule

callback = StagedModuleFinetuning(
    modules=[
        ModuleFinetuningSchedule(
            name="neck-and-detection",
            target_modules=[r"^neck$", r"^detection_head$"],
            start_at_epoch=5,
            initial_lr=1e-3,
        ),
        ModuleFinetuningSchedule(
            name="classification",
            target_modules=[r"^classification_head$"],
            start_at_epoch=5,
            initial_lr=3e-4,
        ),
    ]
)
```

## Continue One Head

A parameter can move between stages by selecting its module again at a later epoch. With `freeze_previous_stages=True`, this example trains the neck and both heads from epoch 5, then freezes the neck and classification head while detection head continues from epoch 10.

```python
callback = StagedModuleFinetuning(
    modules=[
        ModuleFinetuningSchedule(
            name="shared-stage",
            target_modules=[r"^neck$", r"^detection_head$", r"^classification_head$"],
            start_at_epoch=5,
            initial_lr=1e-3,
        ),
        ModuleFinetuningSchedule(
            name="continued-detection",
            target_modules=[r"^detection_head$"],
            start_at_epoch=10,
            initial_lr=1e-4,
        ),
    ],
    freeze_previous_stages=True,
)
```

At a stage boundary, the later schedule owns overlapping parameters and receives its own optimizer group and learning rate. There is no declaration-order priority.

## Nested Modules

For overlapping nested modules in the same stage, the deepest module owns shared parameters. This allows a parent schedule to control remaining parameters while a child schedule has a different learning rate:

```python
ModuleFinetuningSchedule("neck", [r"^neck$"], start_at_epoch=5, initial_lr=1e-3)
ModuleFinetuningSchedule("neck-head", [r"^neck\.head$"], start_at_epoch=5, initial_lr=5e-4)
```

Equal-depth or exact-module overlap within one stage is rejected because ownership would be ambiguous. Any overlap between schedules with different `optimizer_idx` values is rejected because one parameter must not be stepped by multiple optimizers.

Set `freeze_previous_stages=False` for cumulative finetuning. Earlier disjoint modules remain trainable; overlapping parameters still transfer to the latest stage owner.

## Learning Rates

`initial_lr_ratio` uses the base optimizer group's current learning rate at activation time. `should_align=True` caps both initial and subsequently scheduled learning rates at that base learning rate. `lambda_func` updates the previous stage-group learning rate at later epochs.

## Checkpoints

Callback state stores each module's stage, group marker, activation state, and learning rate. Optimizer group membership is snapshotted after every epoch so parameter handoffs resume without duplicate optimizer membership.
