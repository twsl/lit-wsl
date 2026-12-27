from typing import Any, cast

import pytest
import torch

from lit_wsl.training.lightning_transform import LightningTransform
from lit_wsl.training.transforms import ToBatch, TorchvisionTransform, move_batch_to_device

pytest.importorskip("torchvision")
from torchvision import tv_tensors
from torchvision.transforms import v2


def _vision_data() -> dict[str, Any]:
    image = tv_tensors.Image(torch.arange(8).reshape(1, 2, 4))
    boxes_type = cast(Any, tv_tensors.BoundingBoxes)
    boxes = boxes_type(
        torch.tensor([[0.0, 0.0, 1.0, 2.0]]),
        format=tv_tensors.BoundingBoxFormat.XYXY,
        canvas_size=(2, 4),
    )
    mask = tv_tensors.Mask(torch.arange(8).reshape(1, 2, 4))
    return {"image": image, "boxes": boxes, "mask": mask}


def test_torchvision_wrapper_transforms_nested_tvtensors_once() -> None:
    data = _vision_data()
    transform = v2.RandomHorizontalFlip(p=1.0)
    wrapped = TorchvisionTransform[dict[str, Any], dict[str, Any]](transform)

    result = wrapped(data)

    assert isinstance(result["image"], tv_tensors.Image)
    assert isinstance(result["boxes"], tv_tensors.BoundingBoxes)
    assert isinstance(result["mask"], tv_tensors.Mask)
    assert torch.equal(result["image"], data["image"].flip(-1))
    assert torch.equal(result["mask"], data["mask"].flip(-1))
    assert torch.equal(result["boxes"], torch.tensor([[3.0, 0.0, 4.0, 2.0]]))
    assert wrapped._modules["transform"] is transform


def test_torchvision_wrapper_defaults_to_pre_transfer() -> None:
    transform = TorchvisionTransform[dict[str, Any], dict[str, Any]](v2.Identity())

    wrapper = LightningTransform(transform)

    split = wrapper.split

    assert split.before is transform
    assert split.after is None


def test_to_batch_preserves_tvtensor_subclass() -> None:
    first = tv_tensors.Image(torch.zeros(3, 2, 2))
    second = tv_tensors.Image(torch.ones(3, 2, 2))

    batch = ToBatch[tv_tensors.Image, tv_tensors.Image]()([first, second])

    assert isinstance(batch, tv_tensors.Image)
    assert batch.shape == (2, 3, 2, 2)


def test_to_batch_preserves_nested_tvtensor_metadata() -> None:
    samples = [_vision_data(), _vision_data()]

    batch = ToBatch[dict[str, Any], dict[str, Any]]()(samples)

    assert isinstance(batch["image"], tv_tensors.Image)
    assert isinstance(batch["mask"], tv_tensors.Mask)
    assert batch["image"].shape == (2, 1, 2, 4)
    assert batch["mask"].shape == (2, 1, 2, 4)
    assert isinstance(batch["boxes"], list)
    assert all(isinstance(boxes, tv_tensors.BoundingBoxes) for boxes in batch["boxes"])
    assert all(boxes.canvas_size == (2, 4) for boxes in batch["boxes"])
    assert all(boxes.format is tv_tensors.BoundingBoxFormat.XYXY for boxes in batch["boxes"])


def test_move_batch_to_device_preserves_tvtensor_types() -> None:
    data = _vision_data()

    moved = move_batch_to_device(data, torch.device("cpu"))

    assert isinstance(moved["image"], tv_tensors.Image)
    assert isinstance(moved["boxes"], tv_tensors.BoundingBoxes)
    assert isinstance(moved["mask"], tv_tensors.Mask)
