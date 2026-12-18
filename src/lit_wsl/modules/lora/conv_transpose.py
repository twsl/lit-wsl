"""Low-rank adapter modules for transposed convolutional layers.

Provides ``LoRAConvTranspose2d`` - support that ``fkodom/lora-pytorch``
lists as TODO.  Uses ``in_conv`` (transposed, full-kernel) →
``out_conv`` (1x1 regular) decomposition, analogous to the Conv2d adapter
but with the first projection being a transposed convolution so that
spatial up-sampling semantics are preserved.
"""

from copy import deepcopy
from math import sqrt
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.common_types import _size_2_t
from torch.nn.modules.utils import _pair

from lit_wsl.modules.lora.base import BaseLoRAModule


class LoRAConvTranspose2d(BaseLoRAModule[nn.ConvTranspose2d]):
    """Low-rank adapter for ``nn.ConvTranspose2d`` layers.

    Decomposition::

        in_conv_transpose: ConvTranspose2d(in_ch → rank, full kernel)
        out_conv:          Conv2d(rank → out_ch, 1x1)

    The output before scaling is ``out_conv(in_conv_transpose(x))``.

    Args:
        in_channels: Number of input channels of the base layer.
        out_channels: Number of output channels of the base layer.
        rank: Low-rank dimension.
        kernel_size: Kernel size of the base ConvTranspose2d.
        stride: Stride of the base ConvTranspose2d.
        padding: Padding of the base ConvTranspose2d.
        output_padding: Output padding of the base ConvTranspose2d.
        dilation: Dilation of the base ConvTranspose2d.
        groups: Groups of the base ConvTranspose2d.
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
        padding: _size_2_t = 0,
        output_padding: _size_2_t = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: _size_2_t = 1,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        dropout: float = 0.0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize a LoRA adapter for a ConvTranspose2d layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            rank: Low-rank dimension.
            kernel_size: Kernel size of the base transposed convolution.
            stride: Stride of the base transposed convolution.
            padding: Input padding of the base transposed convolution.
            output_padding: Output padding of the base transposed convolution.
            dilation: Kernel dilation of the base transposed convolution.
            groups: Number of convolution groups.
            bias: Whether the output projection has a bias.
            dropout: Dropout probability applied before the input projection.
            padding_mode: Padding mode of the base transposed convolution.
            device: Device for parameter allocation.
            dtype: Data type for parameter allocation.
        """
        super().__init__()
        if rank % groups != 0:
            raise ValueError("rank must be divisible by the number of ConvTranspose2d groups")
        lora_groups = groups
        kernel_size_ = _pair(kernel_size)
        stride_ = _pair(stride)
        padding_ = _pair(padding)
        output_padding_ = _pair(output_padding)
        dilation_ = _pair(dilation)

        self.in_conv_transpose = nn.ConvTranspose2d(
            in_channels,
            rank,
            kernel_size_,
            stride=stride_,
            padding=padding_,
            output_padding=output_padding_,
            dilation=dilation_,
            groups=lora_groups,
            padding_mode=padding_mode,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.out_conv = nn.Conv2d(
            rank,
            out_channels,
            kernel_size=1,
            groups=lora_groups,
            padding_mode=padding_mode,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Kaiming-uniform on in_conv_transpose; zeros on out_conv
        nn.init.kaiming_uniform_(self.in_conv_transpose.weight, a=sqrt(5))
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Compute low-rank delta via transposed-conv → 1×1 projection.

        Args:
            x: Input tensor.

        Returns:
            Additive LoRA contribution (before scaling).
        """
        return self.out_conv(self.in_conv_transpose(self.dropout(x)))

    @torch.no_grad()
    def merge(
        self,
        module: nn.ConvTranspose2d,
        inplace: bool = False,
        scale: float = 1.0,
    ) -> nn.ConvTranspose2d:
        """Fold LoRA weights into the base ConvTranspose2d.

        The merge contracts ``out_conv`` and ``in_conv_transpose`` weights
        along the rank dimension and adds the result to the base module
        weight.

        Note: ``ConvTranspose2d.weight`` has shape ``(in_ch, out_ch, *k)``
        (transposed relative to ``Conv2d``).

        Args:
            module: Original ConvTranspose2d.
            inplace: Modify module in place.
            scale: Scaling factor applied to the LoRA contribution.

        Returns:
            ConvTranspose2d with LoRA contribution folded in.
        """
        # in_conv_transpose.weight: (in_ch, rank, *k)
        # out_conv.weight:          (out_ch, rank, 1, 1)
        # Target shape:             (in_ch, out_ch, *k)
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
        """Contract adapter factors into the transposed convolution weight shape."""
        if self.in_conv_transpose.groups == 1:
            return torch.einsum(
                "o r, i r ... -> i o ...",
                self.out_conv.weight.squeeze(-1).squeeze(-1),
                self.in_conv_transpose.weight,
            )

        groups = self.in_conv_transpose.groups
        rank_per_group = self.in_conv_transpose.out_channels // groups
        in_channels_per_group = self.in_conv_transpose.in_channels // groups
        out_channels_per_group = self.out_conv.out_channels // groups
        weight = torch.zeros(
            (
                self.in_conv_transpose.in_channels,
                out_channels_per_group,
                *self.in_conv_transpose.weight.shape[2:],
            ),
            device=self.in_conv_transpose.weight.device,
            dtype=self.in_conv_transpose.weight.dtype,
        )
        for group in range(groups):
            out_rank_slice = slice(0, rank_per_group)
            in_slice = slice(group * in_channels_per_group, (group + 1) * in_channels_per_group)
            out_slice = slice(group * out_channels_per_group, (group + 1) * out_channels_per_group)
            weight[in_slice, :] = torch.einsum(
                "o r, i r ... -> i o ...",
                self.out_conv.weight[out_slice, out_rank_slice, 0, 0],
                self.in_conv_transpose.weight[in_slice, out_rank_slice, ...],
            )
        return weight

    @property
    def weight(self) -> Tensor:
        """Materialize the low-rank ConvTranspose2d weight."""
        return self._materialized_weight()
