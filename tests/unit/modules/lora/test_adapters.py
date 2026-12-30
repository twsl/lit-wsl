import pytest
import torch
from torch import nn
from torch.nn.modules.utils import _pair

from lit_wsl.modules.lora import (
    BaseLoRAModule,
    LoRA,
    LoRAConv1d,
    LoRAConv2d,
    LoRAConvTranspose2d,
    LoRAEmbedding,
    LoRALinear,
    LoRAMultiheadAttention,
)


@pytest.mark.parametrize(
    ("base", "adapter", "x"),
    [
        (
            nn.Conv1d(8, 6, 3, padding=1),
            LoRAConv1d(8, 6, rank=2, kernel_size=3, padding=1),
            torch.randn(2, 8, 5),
        ),
        (
            nn.Conv2d(8, 6, 3, padding=1),
            LoRAConv2d(8, 6, rank=2, kernel_size=3, padding=1),
            torch.randn(2, 8, 5, 5),
        ),
        (
            nn.ConvTranspose2d(8, 6, 3, padding=1),
            LoRAConvTranspose2d(8, 6, rank=2, kernel_size=3, padding=1),
            torch.randn(2, 8, 5, 5),
        ),
    ],
)
def test_convolution_merge_matches_live_output(base: nn.Module, adapter: BaseLoRAModule, x: torch.Tensor) -> None:
    with torch.no_grad():
        adapter.out_conv.weight.normal_(0.0, 0.1)  # ty: ignore[not-callable, missing-union-attribute]
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)

    live = wrapper(x)
    merged = wrapper.merge_lora(inplace=False)(x)

    assert torch.allclose(live, merged, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("module_class", "constructor"),
    [
        (LoRAConv1d, {"in_channels": 8, "out_channels": 8, "rank": 3, "groups": 4}),
        (LoRAConv2d, {"in_channels": 8, "out_channels": 8, "rank": 3, "groups": 4}),
        (LoRAConvTranspose2d, {"in_channels": 8, "out_channels": 8, "rank": 3, "groups": 4}),
    ],
)
def test_grouped_convolution_rejects_rank_not_divisible_by_groups(module_class: type, constructor: dict) -> None:
    with pytest.raises(ValueError, match="rank must be divisible"):
        module_class(**constructor)


def test_conv2d_padding_mode_is_preserved() -> None:
    base = nn.Conv2d(8, 6, 3, padding=1, padding_mode="reflect")
    adapter = LoRAConv2d(
        8,
        6,
        rank=2,
        kernel_size=_pair(base.kernel_size),
        padding=base.padding if isinstance(base.padding, str) else _pair(base.padding),
        padding_mode=base.padding_mode,
    )

    assert adapter.in_conv.padding_mode == base.padding_mode
    assert adapter.out_conv.padding_mode == base.padding_mode


@pytest.mark.parametrize(
    ("base", "adapter", "x"),
    [
        (
            nn.Conv1d(8, 8, 3, padding=1, groups=4),
            LoRAConv1d(8, 8, rank=4, kernel_size=3, padding=1, groups=4),
            torch.randn(2, 8, 5),
        ),
        (
            nn.ConvTranspose2d(8, 8, 3, padding=1, groups=4),
            LoRAConvTranspose2d(8, 8, rank=4, kernel_size=3, padding=1, groups=4),
            torch.randn(2, 8, 5, 5),
        ),
    ],
)
def test_grouped_conv_merge_preserves_group_isolation(
    base: nn.Module, adapter: BaseLoRAModule, x: torch.Tensor
) -> None:
    with torch.no_grad():
        adapter.out_conv.weight.normal_(0.0, 0.1)  # ty: ignore[not-callable, missing-union-attribute]
    wrapper = LoRA(base, adapter, alpha=4.0, rank=4)

    live = wrapper(x)
    merged = wrapper.merge_lora(inplace=False)(x)

    assert torch.allclose(live, merged, atol=1e-5, rtol=1e-5)


def test_grouped_conv1d_and_convtranspose_merge_preserves_group_isolation() -> None:
    base = nn.Conv2d(8, 8, 3, padding=1, groups=4)
    adapter = LoRAConv2d(8, 8, rank=4, kernel_size=3, padding=1, groups=4)
    with torch.no_grad():
        adapter.out_conv.weight.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=4)
    x = torch.randn(2, 8, 5, 5)

    live = wrapper(x)
    merged = wrapper.merge_lora(inplace=False)(x)

    assert torch.allclose(live, merged, atol=1e-5, rtol=1e-5)


def test_embedding_merge_preserves_metadata_and_matches_live_output() -> None:
    base = nn.Embedding(20, 8, padding_idx=2, sparse=True)
    adapter = LoRAEmbedding(20, 8, rank=2, sparse=True)
    with torch.no_grad():
        adapter.in_proj.normal_(0.0, 0.1)
        adapter.out_proj.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randint(0, 20, (3, 4))

    live = wrapper(x)
    merged = wrapper.merge_lora(inplace=False)

    assert torch.allclose(live, merged(x), atol=1e-5, rtol=1e-5)
    assert merged.padding_idx == base.padding_idx
    assert merged.max_norm == base.max_norm
    assert merged.norm_type == base.norm_type
    assert merged.sparse == base.sparse


def test_mha_self_attention_batch_first_matches_merged_output() -> None:
    base = nn.MultiheadAttention(8, 2, batch_first=True)
    adapter = LoRAMultiheadAttention(8, 2, rank=2)
    with torch.no_grad():
        adapter.q_out.weight.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(3, 5, 8)

    live, live_weights = wrapper(x)
    merged_module = wrapper.merge_lora(inplace=False)
    merged, merged_weights = merged_module(x, x, x)

    assert torch.allclose(live, merged, atol=1e-5, rtol=1e-5)
    assert live_weights is not None
    assert torch.allclose(live_weights, merged_weights)


def test_mha_biasless_base_matches_merged_output() -> None:
    base = nn.MultiheadAttention(8, 2, bias=False, batch_first=True)
    adapter = LoRAMultiheadAttention(8, 2, rank=2, bias=True)
    with torch.no_grad():
        adapter.o_out.bias.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(3, 5, 8)

    live, live_weights = wrapper(x)
    merged_module = wrapper.merge_lora(inplace=False)
    merged, merged_weights = merged_module(x, x, x)

    assert torch.allclose(live, merged, atol=1e-5, rtol=1e-5)
    assert live_weights is not None
    assert torch.allclose(live_weights, merged_weights)


def test_mha_separate_kv_dimensions_match_merged_output() -> None:
    base = nn.MultiheadAttention(8, 2, kdim=6, vdim=7, batch_first=True)
    adapter = LoRAMultiheadAttention(8, 2, rank=2, kdim=6, vdim=7)
    with torch.no_grad():
        adapter.k_out.weight.normal_(0.0, 0.1)
        adapter.v_out.weight.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    query = torch.randn(3, 5, 8)
    key = torch.randn(3, 4, 6)
    value = torch.randn(3, 4, 7)

    live, live_weights = wrapper(query, key, value)
    merged_module = wrapper.merge_lora(inplace=False)
    merged, merged_weights = merged_module(query, key, value)

    assert torch.allclose(live, merged, atol=1e-5, rtol=1e-5)
    assert torch.allclose(live_weights, merged_weights)


def test_inplace_conv_and_embedding_merge_match_live_output() -> None:
    conv_base = nn.Conv2d(8, 6, 3, padding=1)
    conv_adapter = LoRAConv2d(8, 6, rank=2, kernel_size=3, padding=1)
    with torch.no_grad():
        conv_adapter.out_conv.weight.normal_(0.0, 0.1)
    conv_wrapper = LoRA(conv_base, conv_adapter, alpha=4.0, rank=2)
    conv_x = torch.randn(2, 8, 5, 5)

    conv_live = conv_wrapper(conv_x)
    conv_merged = conv_wrapper.merge_lora(inplace=True)

    assert conv_merged is conv_base
    assert torch.allclose(conv_live, conv_merged(conv_x), atol=1e-5, rtol=1e-5)

    embedding_base = nn.Embedding(20, 8, sparse=True)
    embedding_adapter = LoRAEmbedding(20, 8, rank=2, sparse=True)
    with torch.no_grad():
        embedding_adapter.in_proj.normal_(0.0, 0.1)
        embedding_adapter.out_proj.normal_(0.0, 0.1)
    embedding_wrapper = LoRA(embedding_base, embedding_adapter, alpha=4.0, rank=2)
    embedding_x = torch.randint(0, 20, (3, 4))

    embedding_live = embedding_wrapper(embedding_x)
    embedding_merged = embedding_wrapper.merge_lora(inplace=True)

    assert embedding_merged is embedding_base
    assert torch.allclose(embedding_live, embedding_merged(embedding_x), atol=1e-5, rtol=1e-5)


def test_inplace_mha_merge_matches_live_output() -> None:
    base = nn.MultiheadAttention(8, 2, bias=False, batch_first=True)
    adapter = LoRAMultiheadAttention(8, 2, rank=2, bias=True)
    with torch.no_grad():
        adapter.o_out.bias.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(3, 5, 8)

    live, live_weights = wrapper(x)
    merged = wrapper.merge_lora(inplace=True)
    merged_output, merged_weights = merged(x, x, x)

    assert merged is base
    assert torch.allclose(live, merged_output, atol=1e-5, rtol=1e-5)
    assert torch.allclose(live_weights, merged_weights)


def test_mha_masks_and_need_weights_match_merged_output() -> None:
    base = nn.MultiheadAttention(8, 2, batch_first=True)
    adapter = LoRAMultiheadAttention(8, 2, rank=2)
    with torch.no_grad():
        adapter.q_out.weight.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(3, 5, 8)
    key_padding_mask = torch.tensor(
        [[False, False, False, False, False], [False, False, True, True, True], [False] * 5],
        dtype=torch.bool,
    )
    attn_mask = torch.zeros(5, 5, dtype=torch.bool)

    live, live_weights = wrapper(
        x,
        key_padding_mask=key_padding_mask,
        need_weights=False,
        attn_mask=attn_mask,
    )
    merged = wrapper.merge_lora(inplace=False)
    merged_output, merged_weights = merged(
        x,
        x,
        x,
        key_padding_mask=key_padding_mask,
        need_weights=False,
        attn_mask=attn_mask,
    )

    assert torch.allclose(live, merged_output, atol=1e-5, rtol=1e-5)
    assert live_weights is None
    assert merged_weights is None


def test_adapter_parameters_match_base_device_and_dtype() -> None:
    base = nn.Linear(8, 6).to(dtype=torch.float64)
    adapter = LoRALinear(8, 6, rank=2, dtype=base.weight.dtype, device=base.weight.device)

    assert adapter.in_proj.dtype == base.weight.dtype
    assert adapter.in_proj.device == base.weight.device


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("cross_attention", [False, True])
def test_mha_sdpa_fast_path_matches_merged_output(batch_first: bool, cross_attention: bool) -> None:
    base = nn.MultiheadAttention(8, 2, batch_first=batch_first)
    adapter = LoRAMultiheadAttention(8, 2, rank=2)
    with torch.no_grad():
        adapter.q_out.weight.normal_(0.0, 0.1)
        adapter.k_out.weight.normal_(0.0, 0.1)
        adapter.v_out.weight.normal_(0.0, 0.1)
        adapter.o_out.weight.normal_(0.0, 0.1)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    query = torch.randn(3, 5, 8) if batch_first else torch.randn(5, 3, 8)
    key = (torch.randn(3, 4, 8) if batch_first else torch.randn(4, 3, 8)) if cross_attention else query
    value = (torch.randn(3, 4, 8) if batch_first else torch.randn(4, 3, 8)) if cross_attention else query

    live, live_weights = wrapper(query, key, value, need_weights=False)
    merged = wrapper.merge_lora(inplace=False)
    merged_output, merged_weights = merged(query, key, value, need_weights=False)

    assert live_weights is None
    assert merged_weights is None
    assert torch.allclose(live, merged_output, atol=1e-5, rtol=1e-5)
