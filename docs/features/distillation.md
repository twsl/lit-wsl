# Distillation

`lit_wsl.distillation` provides Lightning-native teacher-student training without coupling the training loop to a model architecture or dataset layout.

The current implementation supports:

- Different teacher and student architectures and forward signatures.
- Vision, timeseries, and other batched tensor layouts through a batch adapter.
- Final-output and intermediate-feature distillation.
- Composable task and distillation losses with optional weight warmup.
- Frozen teacher training, automatic optimization, standard Lightning strategies, logging, checkpointing, and student-only evaluation.
- Lazy channel projection for mismatched feature dimensions.

## Minimal Example

```python
import torch
from lightning import Trainer
from torch import nn
from torch.nn import functional

from lit_wsl.distillation import (
    CallableDistillationLoss,
    CompositeDistillationLoss,
    DistillationBatch,
    DistillationLightningModule,
    FeatureRef,
    ModelInvocation,
    StandardDistillationAlgorithm,
    TemperatureKDLoss,
    WeightedDistillationLoss,
)
from lit_wsl.training.params import LightningModuleBackpropParams


class BatchAdapter:
    def __call__(self, batch):
        inputs, targets = batch
        return DistillationBatch(
            teacher=ModelInvocation((inputs,), {}),
            student=ModelInvocation((inputs,), {}),
            target=targets,
        )


teacher = TeacherModel()
student = StudentModel()

criterion = CompositeDistillationLoss(
    [
        WeightedDistillationLoss(
            "task",
            CallableDistillationLoss(
                lambda context: functional.cross_entropy(
                    context.student_output,
                    context.batch.target,
                )
            ),
            weight=0.2,
        ),
        WeightedDistillationLoss(
            "logits",
            TemperatureKDLoss(temperature=4.0),
            weight=0.8,
        ),
    ]
)

algorithm = StandardDistillationAlgorithm(
    criterion,
    teacher_features=[FeatureRef("embedding", "encoder")],
    student_features=[FeatureRef("embedding", "encoder")],
)

module = DistillationLightningModule(
    teacher=teacher,
    student=student,
    batch_adapter=BatchAdapter(),
    algorithm=algorithm,
    backprop_params=LightningModuleBackpropParams(
        learning_rate=1e-3,
        optimizer=torch.optim.AdamW,
        lr_scheduler=None,
    ),
)

Trainer().fit(module, datamodule=my_datamodule)
```

The batch adapter is the only required data-schema integration point. A `LightningDataModule` remains responsible for loading, collation, and transfer. The adapter runs after Lightning transfers the batch.

## Feature Distillation

`FeatureRef` selects final output with `module_path="."` or captures a dotted intermediate module path. Aliases map teacher and student layers with different names.

```python
from lit_wsl.distillation import (
    ChannelProjectionAdapter,
    FeatureMSELoss,
    FeatureRef,
    LinearWarmupSchedule,
    WeightedDistillationLoss,
)

feature_loss = WeightedDistillationLoss(
    "features",
    FeatureMSELoss(
        teacher_feature="teacher_embedding",
        student_feature="student_embedding",
        student_adapter=ChannelProjectionAdapter(1024, channel_dim=1),
    ),
    weight=0.5,
    schedule=LinearWarmupSchedule(10, unit="epoch"),
)

algorithm = StandardDistillationAlgorithm(
    criterion,
    teacher_features=[FeatureRef("teacher_embedding", "stages.3")],
    student_features=[FeatureRef("student_embedding", "blocks.2")],
)
```

`ChannelProjectionAdapter` lazily initializes the input width and preserves the configured channel axis:

- Vision `[B, C, H, W]`: use `channel_dim=1`.
- Timeseries `[B, T, C]`: use `channel_dim=-1`.
- Channels-first timeseries `[B, C, T]`: use `channel_dim=1`, or a `FeatureRef` extractor to change layout before adaptation.

Adapted feature shapes must match before MSE is evaluated. This makes dimension and layout conversion explicit and avoids hidden architecture assumptions.

## Separate Model Inputs

A batch adapter can issue different teacher and student calls.

```python
class TimeseriesBatchAdapter:
    def __call__(self, batch):
        series, target, mask = batch
        return DistillationBatch(
            teacher=ModelInvocation((series,), {"mask": mask}),
            student=ModelInvocation((series.movedim(-1, 1),), {}),
            target=target,
            metadata={"valid_steps": mask},
        )
```

Metadata is available to custom losses through `DistillationContext.batch.metadata`.

## Loss Extension

Subclass `DistillationLoss` for a reusable scalar objective. Its `forward` receives a complete `DistillationContext` containing raw batch, prepared batch, teacher/student outputs, features, target, metadata, progress, and device.

`CallableDistillationLoss` adapts an application-specific function when a full subclass is unnecessary.

```python
class MyDistillationLoss(DistillationLoss):
    def forward(self, context):
        # Use context.teacher_output, context.student_output,
        # context.teacher_features, or context.student_features.
        return scalar_tensor
```

Methods such as DKD, attention transfer, FitNet, RKD, CRD, and ReviewKD can be implemented as `DistillationLoss` classes with optional feature adapters. Multi-view or contrastive methods can also replace `StandardDistillationAlgorithm` while retaining `DistillationLightningModule`, Trainer, and datamodule integration.

## Training Lifecycle

`DistillationLightningModule` owns:

- Teacher, student, algorithm, and policy registration.
- Batch adaptation.
- `training_step` and scalar loss logging.
- Student/algorithm optimizer parameter deduplication through `BaseLightningModule`.
- Student-only validation, testing, and prediction.
- Full Lightning checkpoints and student-only state export.

The default `FrozenTeacherPolicy` applies `eval()`, disables teacher parameter gradients, and runs teacher inference under `torch.no_grad()`. The teacher remains in evaluation mode when Lightning switches the parent module to training mode.

```python
student_weights = module.student_state_dict()
student.load_state_dict(student_weights)
```

Normal Lightning `ModelCheckpoint` state remains complete for resume. It includes teacher, student, algorithm modules, lazy projections, schedules, and optimizer state. Do not replace it with student-only weights when resume is required.

## Lightning Features

Use standard Lightning components directly:

- `Trainer` and `LightningDataModule` for loops and data.
- DDP, precision plugins, and accelerator selection through `Trainer`.
- `ModelCheckpoint`, `EarlyStopping`, and `LearningRateMonitor` as callbacks.
- `StagedModuleFinetuning` with patterns targeting `student.*` for curriculum-based student training.

The feature does not introduce a custom Trainer or Strategy. A single root `LightningModule` lets Lightning own wrapping, device movement, distributed process state, logging, and mixed precision.

## Current Scope

The first implementation deliberately uses automatic optimization and one frozen teacher with one student. Manual or multi-backward methods, EMA across incompatible architectures, multi-teacher ensembles, separate teacher/student devices, and FSDP/DeepSpeed memory guarantees require explicit algorithm or policy extensions.

DDP is the primary distributed target. Hook-heavy training and `torch.compile` should be benchmarked before enabling compiled training claims. Student-only inference remains independently usable through `module.forward` and `student_only_forward`.
