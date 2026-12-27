# Transforms and Augmentations

`lit_wsl.training` provides typed transform composition, stage-specific augmentation selection, tensor-class batching, and Lightning-aware CPU/device placement. Use these helpers when transforms need to run on both sides of Lightning's batch transfer or differ by trainer stage.

## Compose transforms

```python
import torch

from lit_wsl.training import compose

transform = compose(
    lambda value: value + 1,
    lambda value: value * 2,
)

assert torch.equal(transform(torch.tensor(3)), torch.tensor(8))
```

`compose()` validates that the pipeline is non-empty. Use `Compose` directly when the list is constructed dynamically. `ModuleCompose` accepts only `torch.nn.Module` children, registers them as modules, and moves their parameters and buffers with `.to()`.

## Stage-specific augmentations

```python
from lightning.pytorch.trainer.states import RunningStage

from lit_wsl.training import StageAugmentations

augmentations = StageAugmentations(
    common=lambda value: value + 1,
    train=[lambda value: value * 2],
    validate=[lambda value: value * 3],
)

train_transform = augmentations[RunningStage.TRAINING]
validation_transform = augmentations[RunningStage.VALIDATING]
```

Common transforms run first, followed by transforms for the requested stage. Stage selection is available for training, validation, testing, prediction, and sanity checking.

## Split work across batch transfer

```python
from lit_wsl.training import IdentityTransform, LightningTransform

transform = LightningTransform(
    [
        IdentityTransform("cpu"),
        IdentityTransform("meta"),
    ]
)

pre_transfer = transform.apply(batch, "before")
post_transfer = transform.apply(pre_transfer, "after")
```

`LightningTransform` resolves a pipeline into `before` and `after` phases:

- CPU-preferred transforms run before transfer.
- Non-CPU and plain callable transforms run after transfer according to `fallback_device`.
- A pipeline may apply both phases with `transform(batch)` or `transform.apply(batch)`.
- `on_before_batch_transfer` and `on_after_batch_transfer` are ready for Lightning hooks.

Pass `strict=True` to reject ordering where a post-transfer transform is followed by a pre-transfer transform. Use an explicit preferred device on `DataTransformModule` subclasses to make placement deterministic.

## Batch tensors and nested data

`ToBatch` converts lists of tensors, dataclasses, mappings, tuples, or `TensorClass` values into batches while preserving nested structure:

```python
from lit_wsl.training import ToBatch

batch = ToBatch()(samples)
```

For a list of `TensorClass` samples, it delegates to [Tensor and Vision Types](tensor_and_vision_types.md) and preserves the concrete sample type. For standard tensors, it stacks dense values. Empty sequences are rejected.

## Torchvision transforms

Install the vision extra before using `TorchvisionTransform`:

```bash
uv add "lit-wsl[vision]"
```

```python
from torchvision.transforms import v2

from lit_wsl.training import TorchvisionTransform

transform = TorchvisionTransform(v2.RandomHorizontalFlip())
result = transform(sample)
```

`TorchvisionTransform` treats the complete nested input as one torchvision transform input and defaults to pre-transfer placement.

## Lightning integration

`BaseLightningModule` does not currently invoke these helpers automatically. Override the three relevant hooks or delegate to a wrapper explicitly:

```python
class TaskModel(LightningModule):
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return transform.transfer_batch_to_device(
            batch,
            device,
            dataloader_idx,
            self._move_batch_to_device,
        )

    def on_before_batch_transfer(self, batch, dataloader_idx):
        return transform.on_before_batch_transfer(batch, dataloader_idx)

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return transform.on_after_batch_transfer(batch, dataloader_idx)
```

## Limitations

- Plain callables must not make assumptions Lightning cannot infer from their type; their placement is controlled by `fallback_device`.
- Empty pipelines and non-callable children are rejected.
- A device ordering conflict is rejected only in strict mode.
- `TorchvisionTransform` requires the optional vision dependency.

## Related APIs

- [Tensor and Vision Types](tensor_and_vision_types.md)
- [Data Modules and Loaders](data_modules_and_loaders.md)
- [Base Lightning Module](base_lightning_module.md)
