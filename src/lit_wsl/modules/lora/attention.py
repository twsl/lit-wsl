"""Low-rank adapter module for ``nn.MultiheadAttention`` layers.

Provides ``LoRAMultiheadAttention`` with separate Q/K/V/O low-rank
projections (``q_in/q_out``, ``k_in/k_out``, ``v_in/v_out``,
``o_in/o_out``).

Unlike simpler adapters (Linear, Conv) the additive
``module(x) + scale * adapter(x)`` pattern does not apply to MHA because
the Q/K/V projections interact inside the attention computation.
Instead, the adapter provides a ``lora_forward`` method that the generic
``LoRA`` wrapper dispatches to when present.  This keeps the adapter as
a pure ``BaseLoRAModule`` subclass consistent with all other adapters.
"""

from copy import deepcopy
from math import sqrt

import torch
from torch import Tensor, nn
import torch.nn.functional as f

from lit_wsl.modules.lora.base import BaseLoRAModule


class LoRAMultiheadAttention(BaseLoRAModule[nn.MultiheadAttention]):
    """Low-rank adapter for ``nn.MultiheadAttention`` layers.

    Creates separate Q/K/V/O low-rank ``nn.Linear`` pairs, each
    projecting from the relevant dimension to ``rank`` and back.

    Args:
        embed_dim: Embedding dimension of the base MHA.
        num_heads: Number of attention heads.
        rank: Low-rank dimension for each projection.
        bias: Whether the output projection has a bias.
        kdim: Key dimension (defaults to ``embed_dim``).
        vdim: Value dimension (defaults to ``embed_dim``).
        device: Device for parameter allocation.
        dtype: Data type for parameter allocation.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        rank: int,
        bias: bool = False,
        kdim: int | None = None,
        vdim: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize low-rank projections for attention inputs and output.

        Args:
            embed_dim: Embedding dimension of the base attention layer.
            num_heads: Number of attention heads.
            rank: Rank of each low-rank projection.
            bias: Whether the output projection includes a bias.
            kdim: Key embedding dimension. Defaults to ``embed_dim``.
            vdim: Value embedding dimension. Defaults to ``embed_dim``.
            device: Device for parameter allocation.
            dtype: Data type for parameter allocation.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.rank = rank
        self.kdim = kdim or embed_dim
        self.vdim = vdim or embed_dim
        self._qkv_same_embed_dim = self.kdim == embed_dim and self.vdim == embed_dim
        self.num_heads = num_heads

        # Q projection
        self.q_in = nn.Linear(embed_dim, rank, bias=False, device=device, dtype=dtype)
        self.q_out = nn.Linear(rank, embed_dim, bias=False, device=device, dtype=dtype)
        # K projection
        self.k_in = nn.Linear(self.kdim, rank, bias=False, device=device, dtype=dtype)
        self.k_out = nn.Linear(rank, embed_dim, bias=False, device=device, dtype=dtype)
        # V projection
        self.v_in = nn.Linear(self.vdim, rank, bias=False, device=device, dtype=dtype)
        self.v_out = nn.Linear(rank, embed_dim, bias=False, device=device, dtype=dtype)
        # O (output) projection
        self.o_in = nn.Linear(embed_dim, rank, bias=False, device=device, dtype=dtype)
        self.o_out = nn.Linear(rank, embed_dim, bias=bias, device=device, dtype=dtype)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Kaiming-uniform on ``*_in``; zeros on ``*_out``."""
        for proj_in, proj_out in [
            (self.q_in, self.q_out),
            (self.k_in, self.k_out),
            (self.v_in, self.v_out),
            (self.o_in, self.o_out),
        ]:
            nn.init.kaiming_uniform_(proj_in.weight, a=sqrt(5))
            nn.init.zeros_(proj_out.weight)
            if proj_out.bias is not None:
                nn.init.zeros_(proj_out.bias)

    # ------------------------------------------------------------------
    # Weight properties
    # ------------------------------------------------------------------

    @property
    def q_proj_weight(self) -> Tensor:
        """Materialize the low-rank Q projection weight."""
        return self.q_out.weight @ self.q_in.weight

    @property
    def k_proj_weight(self) -> Tensor:
        """Materialize the low-rank K projection weight."""
        return self.k_out.weight @ self.k_in.weight

    @property
    def v_proj_weight(self) -> Tensor:
        """Materialize the low-rank V projection weight."""
        return self.v_out.weight @ self.v_in.weight

    @property
    def in_proj_weight(self) -> Tensor | None:
        """Concatenated Q/K/V weight when dims are equal, else ``None``."""
        if self._qkv_same_embed_dim:
            return torch.cat(
                (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight),
                dim=0,
            )
        return None

    @property
    def out_proj_weight(self) -> Tensor:
        """Low-rank output projection weight."""
        return self.o_out.weight @ self.o_in.weight

    @property
    def out_proj_bias(self) -> Tensor | None:
        """Low-rank output projection bias."""
        return self.o_out.bias

    # ------------------------------------------------------------------
    # forward / lora_forward / merge / weight
    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Not used directly; the ``LoRA`` wrapper dispatches to ``lora_forward``.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "LoRAMultiheadAttention.forward is not used directly; the LoRA wrapper dispatches to lora_forward instead."
        )

    def lora_forward(
        self,
        module: nn.MultiheadAttention,
        scale: float,
        training: bool,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = True,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Full forward with LoRA-adjusted weights via ``F.multi_head_attention_forward``.

        Called by the ``LoRA`` wrapper instead of the normal additive
        pattern because MHA's multi-input signature requires computing
        merged weights and delegating to the functional API.

        Args:
            module: The frozen base ``nn.MultiheadAttention``.
            scale: The ``alpha / rank`` scaling factor from the wrapper.
            training: Whether the model is in training mode.
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            key_padding_mask: Optional key padding mask.
            need_weights: Whether to return attention weights.
            attn_mask: Optional attention mask.
            average_attn_weights: Whether to average attention weights.
            is_causal: Whether to apply causal masking.

        Returns:
            Tuple of (output, attention_weights).
        """
        if key is None:
            key = query
        if value is None:
            value = key

        # Fast path: project activations with low-rank deltas and use fused SDPA
        # without materializing full (embed_dim, embed_dim) LoRA weight matrices.
        if (
            not need_weights
            and module.bias_k is None
            and module.bias_v is None
            and not module.add_zero_attn
            and key_padding_mask is None
            and attn_mask is None
            and query.dim() == 3
        ):
            q_in = query if module.batch_first else query.transpose(0, 1)
            k_in = key if module.batch_first else key.transpose(0, 1)
            v_in = value if module.batch_first else value.transpose(0, 1)

            use_separate = not module._qkv_same_embed_dim
            if use_separate:
                b_q, b_k, b_v = (None, None, None) if module.in_proj_bias is None else module.in_proj_bias.chunk(3)
                q = f.linear(q_in, module.q_proj_weight, b_q) + scale * self.q_out(self.q_in(q_in))
                k = f.linear(k_in, module.k_proj_weight, b_k) + scale * self.k_out(self.k_in(k_in))
                v = f.linear(v_in, module.v_proj_weight, b_v) + scale * self.v_out(self.v_in(v_in))
            elif q_in is k_in and k_in is v_in:
                q_base, k_base, v_base = f.linear(q_in, module.in_proj_weight, module.in_proj_bias).chunk(3, dim=-1)
                q = q_base + scale * self.q_out(self.q_in(q_in))
                k = k_base + scale * self.k_out(self.k_in(k_in))
                v = v_base + scale * self.v_out(self.v_in(v_in))
            else:
                w_q, w_k, w_v = module.in_proj_weight.chunk(3, dim=0)
                b_q, b_k, b_v = (None, None, None) if module.in_proj_bias is None else module.in_proj_bias.chunk(3)
                q = f.linear(q_in, w_q, b_q) + scale * self.q_out(self.q_in(q_in))
                k = f.linear(k_in, w_k, b_k) + scale * self.k_out(self.k_in(k_in))
                v = f.linear(v_in, w_v, b_v) + scale * self.v_out(self.v_in(v_in))

            batch_size, tgt_len, embed_dim = q.shape
            src_len = k.shape[1]
            head_dim = embed_dim // module.num_heads
            q = q.view(batch_size, tgt_len, module.num_heads, head_dim).transpose(1, 2)
            k = k.view(batch_size, src_len, module.num_heads, head_dim).transpose(1, 2)
            v = v.view(batch_size, src_len, module.num_heads, head_dim).transpose(1, 2)

            attn_out = f.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=module.dropout if training else 0.0,
                is_causal=is_causal,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, tgt_len, embed_dim)
            attn_out = module.out_proj(attn_out) + scale * self.o_out(self.o_in(attn_out))
            if not module.batch_first:
                attn_out = attn_out.transpose(0, 1)
            return attn_out, None

        # Mirror nn.MultiheadAttention.forward for batch-first inputs.
        if module.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        # Compute LoRA-adjusted weights
        use_separate = not module._qkv_same_embed_dim
        if use_separate:
            in_proj_w = None
            q_proj_w = module.q_proj_weight + scale * self.q_proj_weight
            k_proj_w = module.k_proj_weight + scale * self.k_proj_weight
            v_proj_w = module.v_proj_weight + scale * self.v_proj_weight
        else:
            lora_delta = self.in_proj_weight
            assert lora_delta is not None  # noqa: S101
            in_proj_w = module.in_proj_weight + scale * lora_delta
            q_proj_w = k_proj_w = v_proj_w = None

        out_w = module.out_proj.weight + scale * self.out_proj_weight
        out_b: Tensor | None = module.out_proj.bias
        lora_out_b = self.out_proj_bias
        if lora_out_b is not None:
            out_b = out_b + scale * lora_out_b if out_b is not None else scale * lora_out_b

        attn_output, attn_weights = f.multi_head_attention_forward(
            query,
            key,
            value,
            module.embed_dim,
            module.num_heads,
            in_proj_w,
            module.in_proj_bias,
            module.bias_k,
            module.bias_v,
            module.add_zero_attn,
            module.dropout if training else 0.0,
            out_w,
            out_b,
            training=training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            use_separate_proj_weight=use_separate,
            q_proj_weight=q_proj_w,
            k_proj_weight=k_proj_w,
            v_proj_weight=v_proj_w,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )

        if module.batch_first:
            attn_output = attn_output.transpose(1, 0)

        return attn_output, attn_weights

    @property
    def weight(self) -> Tensor:
        """Concatenated in_proj_weight if available, else q_proj_weight.

        Returns:
            A representative weight tensor for introspection.
        """
        if self.in_proj_weight is not None:
            return self.in_proj_weight
        return self.q_proj_weight

    @torch.no_grad()
    def merge(
        self,
        module: nn.MultiheadAttention,
        inplace: bool = False,
        scale: float = 1.0,
    ) -> nn.MultiheadAttention:
        """Fold LoRA weights into the base MultiheadAttention.

        Args:
            module: Original MHA layer.
            inplace: Modify module in place.
            scale: Scaling factor applied to the LoRA contribution.

        Returns:
            MHA with LoRA contribution folded in.
        """
        out = module if inplace else deepcopy(module)

        if out._qkv_same_embed_dim:
            in_proj_w = self.in_proj_weight
            assert in_proj_w is not None  # noqa: S101
            out.in_proj_weight.data.add_(in_proj_w.data, alpha=scale)
        else:
            out.q_proj_weight.data.add_(self.q_proj_weight.data, alpha=scale)
            out.k_proj_weight.data.add_(self.k_proj_weight.data, alpha=scale)
            out.v_proj_weight.data.add_(self.v_proj_weight.data, alpha=scale)

        out.out_proj.weight.data.add_(self.out_proj_weight.data, alpha=scale)
        lora_out_bias = self.out_proj_bias
        if lora_out_bias is not None:
            if out.out_proj.bias is not None:
                out.out_proj.bias.data.add_(lora_out_bias.data, alpha=scale)
            else:
                out.out_proj.bias = nn.Parameter(lora_out_bias.data.clone().mul_(scale))

        return out
