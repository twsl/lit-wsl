# Tensor and Vision Types

`TensorClass`, `BatchTensorClass`, and the optional vision types represent strongly typed tensor samples without flattening image metadata, ragged annotations, or category labels into loosely structured dictionaries.

## TensorClass samples

```python
import torch

from lit_wsl.data import BatchTensorClass, TensorClass


class Sample(TensorClass):
    image_id: torch.Tensor
    payload: torch.Tensor


samples = [
    Sample(image_id=torch.tensor(1), payload=torch.ones(2)),
    Sample(image_id=torch.tensor(2), payload=torch.ones(3)),
]

batch = BatchTensorClass[Sample].from_list(samples, mode="lazy")
```

`TensorClass` follows the TensorDict subclass model. lit-wsl adds a dtype cast filter so `.to(dtype)` converts floating and complex tensors while preserving exact integer and boolean metadata such as IDs, masks, and labels.

## Batch modes

`BatchTensorClass.from_list()` supports three modes:

- `dense`: strict stacking; every field must have stackable shapes.
- `auto`: lets TensorDict choose dense stacking where possible.
- `lazy`: preserves ragged leaves as a lazy stack.

```python
batch = BatchTensorClass[Sample].from_list(samples, mode="auto")
items = BatchTensorClass[Sample].to_list(batch)
```

All samples must have the same concrete type and fields, and each sample must be unbatched. `to_list()` supports exactly one batch dimension. Empty sequences, mixed types, mixed optional fields, already-batched samples, and ragged dense stacks raise errors.

## Device transfer

Use the batch and transfer helpers together:

```python
import torch

from lit_wsl.training import ToBatch
from lit_wsl.utils import move_batch_to_device

batch = ToBatch()(samples)
move_batch_to_device(batch, torch.device("cpu"))
```

Nested mapping and tuple/list structures are preserved by `ToBatch`, while TensorClass operations preserve the concrete sample type and field schema.

## Vision frames

Install the optional vision dependency:

```bash
uv add "lit-wsl[vision]"
```

```python
import torch
from torchvision import tv_tensors as tvt

from lit_wsl.data.frame import Frame, FrameBatch
from lit_wsl.data.vision import Label


frame = Frame(
    image_id=torch.tensor(1),
    image=tvt.Image(torch.zeros(3, 8, 8)),
    boxes=tvt.BoundingBoxes(
        torch.zeros(1, 4),
        format=tvt.BoundingBoxFormat.XYXY,
        canvas_size=(8, 8),
    ),
    masks=tvt.Mask(torch.zeros(1, 8, 8)),
    labels=Label(torch.tensor([0]), categories=["cat", "dog"]),
)

batch = FrameBatch.from_list([frame])
```

`Frame` requires:

- `image_id`
- `image`
- `boxes`
- `masks`
- `labels`

Optional fields are `keypoints`, `area`, and `iscrowd`. `FrameBatch` is a typed `BatchTensorClass[Frame]`; lazy batching preserves ragged boxes, masks, labels, and torchvision metadata.

## Labels

```python
from lit_wsl.data.vision import Label, OneHotLabel

label = Label([0, 1], categories=["cat", "dog"])
print(label.to_categories())

one_hot = OneHotLabel(
    [[1, 0], [0, 1]],
    categories=["cat", "dog"],
)
```

`Label.to_categories()` requires category metadata. Combining labels with conflicting categories raises `ValueError`. The final dimension of `OneHotLabel` must match the number of categories.

## TVTensorClass

`TVTensorClass` is the base for TensorClass records containing torchvision TVTensor fields. Its attribute and `get()` access use torchvision's `TVTensor` return mode so lazy stacking and indexing preserve image, box, mask, and label subclasses.

## Related APIs

- [Transforms and Augmentations](transforms_and_augmentations.md)
- [Data Modules and Loaders](data_modules_and_loaders.md)
