"""Low-rank adapter modules for convolutional layers.

Provides ``LoRAConv1d`` and ``LoRAConv2d`` which follow the
``in_conv`` (full-kernel) → ``out_conv`` (1×1) decomposition from
``fkodom/lora-pytorch``.  This ordering allows clean weight merging via
``torch.einsum``.

Key design differences from ``lora-pytorch``:

* Scaling is **not** baked into the initialisation; the ``LoRA`` wrapper
  applies ``scale = alpha / rank`` at forward time.
* ``dropout`` is applied *before* ``in_conv`` (between input and first
  projection).
* Grouped convolutions are supported via ``math.gcd(groups, rank)``.

The legacy ``LoRAConv2d`` name is kept as an alias for backward
compatibility with existing checkpoints and tests.
"""

from copy import deepcopy
import math
from typing import Literal, TypeVar

import torch
from torch import Tensor, nn
from torch.nn.common_types import _size_1_t, _size_2_t
from torch.nn.modules.utils import _pair, _single

from lit_wsl.modules.lora.base import BaseLoRAModule

_ConvT = TypeVar("_ConvT", nn.Conv1d, nn.Conv2d)


class _ConvLoRAModule(BaseLoRAModule[_ConvT]):
    """Shared implementation for Conv1d / Conv2d LoRA adapters.

    Sub-classes only differ in how ``in_conv`` and ``out_conv`` are
    constructed.

    Args:
        in_conv: Convolution that reduces input channels to ``rank``
            using the original kernel size / stride / padding.
        out_conv: 1×1 convolution that projects ``rank`` channels back
            to the original output channel count.
        dropout: Dropout probability applied before ``in_conv``.
    """

    def __init__(
        self,
        in_conv: _ConvT,
        out_conv: _ConvT,
        dropout: float = 0.0,
    ) -> None:
        """Initialize shared convolution adapter projections.

        Args:
            in_conv: Convolution that projects inputs into the low-rank space.
            out_conv: Convolution that projects low-rank outputs to the base shape.
            dropout: Dropout probability applied before the input projection.
        """
        super().__init__()
        self.in_conv: _ConvT = in_conv
        self.out_conv: _ConvT = out_conv
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Compute low-rank delta: ``out_conv(in_conv(dropout(x)))``.

        Args:
            x: Input tensor.

        Returns:
            Additive LoRA contribution (before scaling).
        """
        return self.out_conv(self.in_conv(self.dropout(x)))

    @torch.no_grad()
    def merge(self, module: _ConvT, inplace: bool = False, scale: float = 1.0) -> _ConvT:
        """Fold LoRA weights into *module* via einsum contraction.

        Args:
            module: Original convolution to update.
            inplace: Modify module in place if true.
            scale: Scaling factor applied to the LoRA contribution.

        Returns:
            Convolution with LoRA contribution folded in.
        """
        weight = self._materialized_weight()
        if inplace:
            module.weight.data.add_(weight, alpha=scale)
            if self.out_conv.bias is not None and module.bias is not None:
                module.bias.data.add_(self.out_conv.bias.data, alpha=scale)
            elif self.out_conv.bias is not None:
                module.bias = nn.Parameter(self.out_conv.bias.data.clone().mul_(scale))
            return module

        out_module = deepcopy(module)
        out_module.weight.data.add_(weight, alpha=scale)
        if self.out_conv.bias is not None:
            if out_module.bias is not None:
                out_module.bias.data.add_(self.out_conv.bias.data, alpha=scale)
            else:
                out_module.bias = nn.Parameter(self.out_conv.bias.data.clone().mul_(scale))
        return out_module

    def _materialized_weight(self) -> Tensor:
        """Contract adapter factors into the base convolution weight shape."""
        if self.in_conv.groups == 1:
            return torch.einsum(
                "o r ..., r i ... -> o i ...",
                self.out_conv.weight,
                self.in_conv.weight,
            )

        groups = self.in_conv.groups
        rank_per_group = self.in_conv.out_channels // groups
        in_channels_per_group = self.in_conv.in_channels // groups
        out_channels_per_group = self.out_conv.out_channels // groups
        weight = torch.zeros(
            (
                self.out_conv.out_channels,
                in_channels_per_group,
                *self.in_conv.weight.shape[2:],
            ),
            device=self.in_conv.weight.device,
            dtype=self.in_conv.weight.dtype,
        )
        for group in range(groups):
            in_rank_slice = slice(group * rank_per_group, (group + 1) * rank_per_group)
            out_rank_slice = slice(0, rank_per_group)
            out_slice = slice(group * out_channels_per_group, (group + 1) * out_channels_per_group)
            weight[out_slice, :] = torch.einsum(
                "o r ..., r i ... -> o i ...",
                self.out_conv.weight[out_slice, out_rank_slice],
                self.in_conv.weight[in_rank_slice, :, ...],
            )
        return weight

    @property
    def weight(self) -> Tensor:
        """Materialise the low-rank weight tensor."""
        return self._materialized_weight()


class LoRAConv1d(_ConvLoRAModule):
    """Low-rank adapter for ``nn.Conv1d`` layers.

    Uses ``in_conv`` (full-kernel) → ``out_conv`` (1×1) decomposition.

    Args:
        in_channels: Number of input channels of the base Conv1d.
        out_channels: Number of output channels of the base Conv1d.
        rank: Low-rank dimension.
        kernel_size: Kernel size of the base Conv1d.
        stride: Stride of the base Conv1d.
        padding: Padding of the base Conv1d.
        dilation: Dilation of the base Conv1d.
        groups: Groups of the base Conv1d.
        bias: Whether the out projection has a bias.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int,
        kernel_size: _size_1_t = 1,
        stride: _size_1_t = 1,
        padding: str | _size_1_t = 0,
        dilation: _size_1_t = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        dropout: float = 0.0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize a LoRA adapter for a Conv1d layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            rank: Low-rank dimension.
            kernel_size: Kernel size of the base convolution.
            stride: Stride of the base convolution.
            padding: Input padding of the base convolution.
            dilation: Kernel dilation of the base convolution.
            groups: Number of convolution groups.
            bias: Whether the output projection has a bias.
            dropout: Dropout probability applied before the input projection.
            padding_mode: Padding mode of the base convolution.
            device: Device for parameter allocation.
            dtype: Data type for parameter allocation.
        """
        if rank % groups != 0:
            raise ValueError("rank must be divisible by the number of Conv1d groups")
        lora_groups = groups
        kernel_size_ = _single(kernel_size)
        stride_ = _single(stride)
        padding_ = padding if isinstance(padding, str) else _single(padding)
        dilation_ = _single(dilation)
        in_conv = nn.Conv1d(
            in_channels,
            rank,
            kernel_size_,
            stride=stride_,
            padding=padding_,
            dilation=dilation_,
            groups=lora_groups,
            padding_mode=padding_mode,
            bias=False,
            device=device,
            dtype=dtype,
        )
        out_conv = nn.Conv1d(
            rank,
            out_channels,
            kernel_size=1,
            groups=lora_groups,
            padding_mode=padding_mode,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        super().__init__(in_conv=in_conv, out_conv=out_conv, dropout=dropout)

        # Kaiming-uniform on in_conv; zeros on out_conv (LoRA starts as identity)
        nn.init.kaiming_uniform_(self.in_conv.weight, a=math.sqrt(5))
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)


class LoRAConv2d(_ConvLoRAModule):
    """Low-rank adapter for ``nn.Conv2d`` layers.

    Uses ``in_conv`` (full-kernel) → ``out_conv`` (1×1) decomposition,
    matching ``fkodom/lora-pytorch``.  This ordering supports clean
    weight merging via ``torch.einsum``.

    Args:
        in_channels: Number of input channels of the base Conv2d.
        out_channels: Number of output channels of the base Conv2d.
        rank: Low-rank dimension.
        kernel_size: Kernel size of the base Conv2d.
        stride: Stride of the base Conv2d.
        padding: Padding of the base Conv2d.
        dilation: Dilation of the base Conv2d.
        groups: Groups of the base Conv2d.
        bias: Whether the out projection has a bias.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int,
        kernel_size: _size_2_t = 1,
        stride: _size_2_t = 1,
        padding: str | _size_2_t = 0,
        dilation: _size_2_t = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        dropout: float = 0.0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize a LoRA adapter for a Conv2d layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            rank: Low-rank dimension.
            kernel_size: Kernel size of the base convolution.
            stride: Stride of the base convolution.
            padding: Input padding of the base convolution.
            dilation: Kernel dilation of the base convolution.
            groups: Number of convolution groups.
            bias: Whether the output projection has a bias.
            dropout: Dropout probability applied before the input projection.
            padding_mode: Padding mode of the base convolution.
            device: Device for parameter allocation.
            dtype: Data type for parameter allocation.
        """
        if rank % groups != 0:
            raise ValueError("rank must be divisible by the number of Conv2d groups")
        lora_groups = groups
        kernel_size_ = _pair(kernel_size)
        stride_ = _pair(stride)
        padding_ = padding if isinstance(padding, str) else _pair(padding)
        dilation_ = _pair(dilation)
        in_conv = nn.Conv2d(
            in_channels,
            rank,
            kernel_size_,
            stride=stride_,
            padding=padding_,
            dilation=dilation_,
            groups=lora_groups,
            padding_mode=padding_mode,
            bias=False,
            device=device,
            dtype=dtype,
        )
        out_conv = nn.Conv2d(
            rank,
            out_channels,
            kernel_size=1,
            groups=lora_groups,
            padding_mode=padding_mode,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        super().__init__(in_conv=in_conv, out_conv=out_conv, dropout=dropout)

        # Kaiming-uniform on in_conv; zeros on out_conv (LoRA starts as identity)
        nn.init.kaiming_uniform_(self.in_conv.weight, a=math.sqrt(5))
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)
