from typing import Any, assert_type, cast

import pytest
import torch

from lit_wsl.data import BatchTensorClass, TensorClass
from lit_wsl.data.batch_tensor_class import BatchMode
from lit_wsl.training.transforms import ToBatch
from lit_wsl.utils.batch import move_batch_to_device


class _Sample(TensorClass):
    image_id: torch.Tensor
    payload: torch.Tensor
    optional: torch.Tensor | None = None


class _OtherSample(TensorClass):
    image_id: torch.Tensor
    payload: torch.Tensor


def _sample(image_id: int, length: int = 2) -> _Sample:
    return _Sample(
        image_id=torch.tensor(image_id),
        payload=torch.arange(length, dtype=torch.float32),
    )


@pytest.mark.parametrize("mode", ["dense", "auto", "lazy"])
def test_batch_tensor_class_preserves_concrete_type(mode: BatchMode) -> None:
    samples = [_sample(1), _sample(2)]

    batch = BatchTensorClass[_Sample].from_list(samples, mode=mode)

    assert_type(batch, _Sample)
    assert type(batch) is _Sample
    assert tuple(batch.batch_size) == (2,)
    assert torch.equal(batch.image_id, torch.tensor([1, 2]))
    assert torch.equal(batch.payload, torch.stack([sample.payload for sample in samples]))


@pytest.mark.parametrize("mode", ["auto", "lazy"])
def test_batch_tensor_class_supports_ragged_payloads(mode: BatchMode) -> None:
    samples = [_sample(1, 2), _sample(2, 3)]

    batch = BatchTensorClass[_Sample].from_list(samples, mode=mode)

    payloads = batch.get("payload", as_list=True)
    assert [tuple(payload.shape) for payload in payloads] == [(2,), (3,)]
    assert_type(BatchTensorClass[_Sample].to_list(batch), list[_Sample])
    assert [sample.image_id.item() for sample in BatchTensorClass[_Sample].to_list(batch)] == [1, 2]


def test_batch_tensor_class_dense_mode_rejects_ragged_payloads() -> None:
    samples = [_sample(1, 2), _sample(2, 3)]

    with pytest.raises(RuntimeError, match="shapes"):
        BatchTensorClass[_Sample].from_list(samples, mode="dense")


def test_batch_tensor_class_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty sequence"):
        BatchTensorClass[_Sample].from_list([])


def test_batch_tensor_class_rejects_mixed_types() -> None:
    other = _OtherSample(image_id=torch.tensor(2), payload=torch.ones(2))

    with pytest.raises(TypeError, match="same type"):
        BatchTensorClass[_Sample].from_list(cast(Any, [_sample(1), other]))


def test_batch_tensor_class_rejects_batched_samples() -> None:
    batch = BatchTensorClass[_Sample].from_list([_sample(1), _sample(2)])

    with pytest.raises(ValueError, match="unbatched"):
        BatchTensorClass[_Sample].from_list([batch])


def test_batch_tensor_class_rejects_mixed_optional_fields() -> None:
    first = _sample(1)
    second = _sample(2)
    second.optional = torch.tensor(2.0)

    with pytest.raises(TypeError, match="same fields"):
        BatchTensorClass[_Sample].from_list([first, second])


def test_batch_tensor_class_rejects_non_single_dimension_unbatching() -> None:
    batch = BatchTensorClass[_Sample].from_list([_sample(1), _sample(2)]).reshape(1, 2)

    with pytest.raises(ValueError, match="exactly one"):
        BatchTensorClass[_Sample].to_list(batch)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64, torch.complex64])
def test_tensor_class_dtype_cast_preserves_exact_tensors(dtype: torch.dtype) -> None:
    batch = BatchTensorClass[_Sample].from_list([_sample(1), _sample(2)], mode="dense")

    moved = batch.to(dtype)

    assert moved.image_id.dtype == torch.int64
    assert moved.payload.dtype == dtype


def test_to_batch_and_device_transfer_use_tensor_class_operations() -> None:
    samples = [_sample(1), _sample(2)]

    batch = ToBatch[_Sample, _Sample]()(samples)
    moved = move_batch_to_device(batch, torch.device("cpu"))

    assert type(batch) is _Sample
    assert type(moved) is _Sample
    assert moved.image_id.device.type == "cpu"
    assert moved.payload.device.type == "cpu"
