from collections.abc import Sequence

from torch import Tensor, nn


class MeanFeatureAdapter(nn.Module):
    """Reduce configured dimensions with a mean, supporting masks outside the core."""

    def __init__(self, dimensions: int | Sequence[int], keepdim: bool = False) -> None:
        super().__init__()
        raw_dimensions = (dimensions,) if isinstance(dimensions, int) else tuple(dimensions)
        if not raw_dimensions:
            raise ValueError("dimensions must contain at least one dimension")
        self.dimensions = raw_dimensions
        self.keepdim = keepdim

    def forward(self, value: Tensor) -> Tensor:
        """Average selected dimensions after resolving negative indices."""
        if not isinstance(value, Tensor):
            raise TypeError("value must be a Tensor")
        dimensions = tuple(dimension % value.ndim for dimension in self.dimensions)
        if len(set(dimensions)) != len(dimensions):
            raise ValueError("dimensions must be unique after normalization")
        return value.mean(dim=dimensions, keepdim=self.keepdim)
