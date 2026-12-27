from typing import Any, cast

import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("torchvision")
from torchvision import tv_tensors as tvt

from lit_wsl.data.batch_tensor_class import BatchTensorClass
from lit_wsl.data.vision.frame import Frame
from lit_wsl.data.vision.label import Label

_CATEGORIES = ["cat", "dog"]


def _frame(image_id: int, object_count: int) -> Frame:
    boxes_type = cast(Any, tvt.BoundingBoxes)
    label_type = cast(Any, Label)
    return Frame(
        image_id=torch.tensor(image_id),
        image=tvt.Image(torch.zeros(3, 4, 4)),
        boxes=boxes_type(
            torch.zeros(object_count, 4),
            format=tvt.BoundingBoxFormat.XYXY,
            canvas_size=(4, 4),
        ),
        masks=tvt.Mask(torch.zeros(object_count, 4, 4)),
        labels=label_type(
            data=torch.zeros(object_count, dtype=torch.long),
            categories=_CATEGORIES,
        ),
        area=torch.ones(object_count),
    )


def test_frame_lazy_batch_preserves_ragged_tvtensors_and_metadata() -> None:
    samples = [_frame(1, 1), _frame(2, 2)]

    batch = BatchTensorClass[Frame].from_list(samples)
    boxes = batch.get("boxes", as_list=True)
    masks = batch.get("masks", as_list=True)
    labels = batch.get("labels", as_list=True)

    assert type(batch) is Frame
    assert tuple(batch.batch_size) == (2,)
    assert isinstance(batch.image, tvt.Image)
    assert isinstance(batch.get("image"), tvt.Image)
    assert [tuple(value.shape) for value in boxes] == [(1, 4), (2, 4)]
    assert [tuple(value.shape) for value in masks] == [(1, 4, 4), (2, 4, 4)]
    assert all(isinstance(value, tvt.BoundingBoxes) for value in boxes)
    assert all(value.canvas_size == (4, 4) for value in boxes)
    assert all(value.format is tvt.BoundingBoxFormat.XYXY for value in boxes)
    assert all(isinstance(value, Label) and value.categories == _CATEGORIES for value in labels)


def test_frame_batch_preserves_dense_label_metadata() -> None:
    batch = BatchTensorClass[Frame].from_list([_frame(1, 1), _frame(2, 1)])

    assert isinstance(batch.labels, Label)
    assert batch.labels.categories == _CATEGORIES


def test_frame_batch_indexes_as_frame_samples() -> None:
    samples = [_frame(1, 1), _frame(2, 2)]
    batch = BatchTensorClass[Frame].from_list(samples)

    unbatched = BatchTensorClass[Frame].to_list(batch)

    assert [type(sample) for sample in unbatched] == [Frame, Frame]
    assert [sample.image_id.item() for sample in unbatched] == [1, 2]
    assert isinstance(unbatched[1].boxes, tvt.BoundingBoxes)
    assert isinstance(unbatched[1].labels, Label)


def test_frame_dense_mode_rejects_ragged_annotations() -> None:
    with pytest.raises(RuntimeError, match="shapes"):
        BatchTensorClass[Frame].from_list([_frame(1, 1), _frame(2, 2)], mode="dense")


def test_frame_works_as_dataloader_collate_function() -> None:
    samples = [_frame(1, 1), _frame(2, 2)]
    loader = DataLoader(
        cast(Any, samples),
        batch_size=2,
        collate_fn=BatchTensorClass[Frame].from_list,
    )

    batch = next(iter(loader))

    assert type(batch) is Frame
    assert tuple(batch.batch_size) == (2,)
    assert [value.shape[0] for value in batch.get("boxes", as_list=True)] == [1, 2]
