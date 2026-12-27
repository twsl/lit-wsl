from collections.abc import Mapping, Sequence
from typing import Any, Self, TypeVar

import torch
from torch.utils._pytree import tree_map  # pyright: ignore[reportPrivateImportUsage]
from torchvision.tv_tensors._tv_tensor import TVTensor

L = TypeVar("L", bound="_LabelBase")


class _LabelBase(TVTensor):
    categories: Sequence[str] | None

    @classmethod
    def _wrap(cls: type[L], tensor: torch.Tensor, *, categories: Sequence[str] | None) -> L:
        label_base = tensor.as_subclass(cls)
        label_base.categories = categories
        return label_base

    @classmethod
    def _collect_categories(cls, value: Any) -> list[Sequence[str] | None]:
        if isinstance(value, cls):
            return [value.categories]
        if isinstance(value, Mapping):
            values = value.values()
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, torch.Tensor)):
            values = value
        else:
            return []

        categories: list[Sequence[str] | None] = []
        for item in values:
            categories.extend(cls._collect_categories(item))
        return categories

    @classmethod
    def _wrap_output(
        cls,
        output: torch.Tensor,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> torch.Tensor:
        wrapped = super()._wrap_output(output, args, kwargs)
        if not isinstance(wrapped, cls):
            return wrapped

        categories = cls._collect_categories(args)
        if kwargs is not None:
            categories.extend(cls._collect_categories(kwargs))
        if categories:
            normalized = [None if item is None else tuple(item) for item in categories]
            if any(item != normalized[0] for item in normalized[1:]):
                raise ValueError("All labels must use the same categories.")
            wrapped.categories = categories[0]
        return wrapped

    def __new__(
        cls: type[L],
        data: Any,
        *,
        categories: Sequence[str] | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | int | None = None,
        requires_grad: bool | None = None,
    ) -> L:
        tensor = cls._to_tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)
        return cls._wrap(tensor, categories=categories)

    @classmethod
    def from_category(
        cls: type[L],
        category: str,
        *,
        categories: Sequence[str],
        **kwargs: Any,
    ) -> L:
        tensor = cls._to_tensor(categories.index(category), **kwargs)
        return cls._wrap(tensor, categories=categories)


class Label(_LabelBase):
    def to_categories(self) -> Any:
        if self.categories is None:
            raise RuntimeError("Label does not have categories")

        categories = self.categories
        return tree_map(lambda idx: categories[idx], self.tolist())  # type: ignore[index]


class OneHotLabel(_LabelBase):
    def __new__(
        cls,
        data: Any,
        *,
        categories: Sequence[str] | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | int | None = None,
        requires_grad: bool = False,
    ) -> Self:
        one_hot_label = super().__new__(
            cls, data, categories=categories, dtype=dtype, device=device, requires_grad=requires_grad
        )

        if categories is not None and len(categories) != one_hot_label.shape[-1]:
            raise ValueError()

        return one_hot_label
