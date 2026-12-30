from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import fields, is_dataclass
from typing import Any, cast

from lightning.pytorch.utilities import move_data_to_device
from tensordict import TensorClass
import torch
from torch.utils.data import default_collate


def _require_type(samples: Sequence[Any], expected_type: type[Any]) -> None:
    if any(type(sample) is not expected_type for sample in samples):
        raise TypeError(f"All samples must have type {expected_type.__name__}.")


def _require_sequence_length(samples: Sequence[Any], expected_length: int) -> None:
    if any(len(sample) != expected_length for sample in samples):
        raise TypeError("All sequence samples must have the same length.")


def _rebuild_dataclass(data: Any, transform: Callable[[str, Any], Any]) -> Any:
    result = copy.copy(data)
    for field in fields(data):
        object.__setattr__(result, field.name, transform(field.name, getattr(data, field.name)))
    return result


def _rebuild_mapping(data: Any, items: list[tuple[Any, Any]]) -> Any:
    try:
        return type(data)(items)
    except TypeError as error:
        result = copy.copy(data)
        try:
            result.clear()
            result.update(items)
        except (AttributeError, TypeError):
            raise TypeError(f"Cannot rebuild mapping type {type(data).__name__}.") from error
        return result


def _rebuild_tuple(data: tuple[Any, ...], values: list[Any]) -> Any:
    if hasattr(data, "_fields"):
        return type(data)(*values)
    return type(data)(values)


def _rebuild_list(data: list[Any], values: list[Any]) -> Any:
    return type(data)(values)


def compose_batch(
    samples: Sequence[Any],
    *,
    leaf_collate_fn: Callable[[list[Any]], Any] = default_collate,
) -> Any:
    """Collate structurally matching samples into a nested batch."""
    if not samples:
        raise ValueError("Cannot create a batch from an empty sequence.")

    first = samples[0]
    if isinstance(first, TensorClass):
        from lit_wsl.data.batch_tensor_class import BatchTensorClass

        return BatchTensorClass.from_list(samples)

    if is_dataclass(first) and not isinstance(first, type):
        _require_type(samples, type(first))
        return _rebuild_dataclass(
            first,
            lambda field_name, _: compose_batch(
                [getattr(sample, field_name) for sample in samples],
                leaf_collate_fn=leaf_collate_fn,
            ),
        )

    if isinstance(first, Mapping):
        _require_type(samples, type(first))
        keys = tuple(first.keys())
        if any(tuple(sample.keys()) != keys for sample in samples):
            raise TypeError("All mapping samples must contain the same keys in the same order.")
        items = [
            (key, compose_batch([sample[key] for sample in samples], leaf_collate_fn=leaf_collate_fn)) for key in keys
        ]
        return _rebuild_mapping(first, items)

    if isinstance(first, tuple):
        _require_type(samples, type(first))
        _require_sequence_length(samples, len(first))
        values = [
            compose_batch([sample[index] for sample in samples], leaf_collate_fn=leaf_collate_fn)
            for index in range(len(first))
        ]
        return _rebuild_tuple(first, values)

    if isinstance(first, list):
        _require_type(samples, type(first))
        _require_sequence_length(samples, len(first))
        values = [
            compose_batch([sample[index] for sample in samples], leaf_collate_fn=leaf_collate_fn)
            for index in range(len(first))
        ]
        return _rebuild_list(first, values)

    _require_type(samples, type(first))
    wrap = getattr(type(first), "wrap", None)
    try:
        result = leaf_collate_fn(list(samples))
        if type(result) is not type(first) and callable(wrap) and isinstance(result, torch.Tensor):
            return wrap(result, like=first)
    except (RuntimeError, TypeError, ValueError):
        if callable(wrap) and leaf_collate_fn is default_collate:
            return list(samples)
        raise
    return result


def _move_nested_batch(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)

    if isinstance(data, TensorClass):
        return data.to(device, non_blocking=True)

    if is_dataclass(data) and not isinstance(data, type):
        return _rebuild_dataclass(
            data,
            lambda _, value: _move_nested_batch(value, device),
        )
    if isinstance(data, Mapping):
        items = [(key, _move_nested_batch(value, device)) for key, value in data.items()]
        return _rebuild_mapping(data, items)
    if isinstance(data, tuple):
        values = [_move_nested_batch(value, device) for value in data]
        return _rebuild_tuple(data, values)
    if isinstance(data, list):
        values = [_move_nested_batch(value, device) for value in data]
        return _rebuild_list(data, values)
    return move_data_to_device(data, device)


def move_batch_to_device[BatchT](
    batch: BatchT,
    device: torch.device,
    dataloader_idx: int = 0,
    transfer_fn: Callable[[BatchT, torch.device, int], BatchT] | None = None,
) -> BatchT:
    """Move generic nested batch data with Lightning defaults or a custom callback."""
    if transfer_fn is not None:
        return transfer_fn(batch, device, dataloader_idx)
    return cast(BatchT, _move_nested_batch(batch, device))
