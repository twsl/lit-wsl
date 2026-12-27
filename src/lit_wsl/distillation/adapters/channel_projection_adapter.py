from torch import Tensor, nn


class ChannelProjectionAdapter(nn.Module):
    """Project one tensor channel axis with a lazily initialized linear layer."""

    def __init__(self, out_features: int, channel_dim: int = -1, bias: bool = True) -> None:
        super().__init__()
        if out_features <= 0:
            raise ValueError("out_features must be positive")
        self.channel_dim = channel_dim
        self.projection = nn.LazyLinear(out_features, bias=bias)

    def forward(self, value: Tensor) -> Tensor:
        """Project one axis while preserving all other tensor dimensions."""
        if not isinstance(value, Tensor):
            raise TypeError("value must be a Tensor")
        if value.ndim < 2:
            raise ValueError("value must contain a batch and channel dimension")

        channel_dim = self.channel_dim % value.ndim
        permuted = value.movedim(channel_dim, -1)
        projected = self.projection(permuted)
        return projected.movedim(-1, channel_dim)
