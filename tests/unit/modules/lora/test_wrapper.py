import pytest
import torch
from torch import nn

from lit_wsl.modules.lora import (
    LoRA,
    LoRALinear,
    disable_lora,
    enable_lora,
)


def test_scaled_linear_merge_matches_enabled_wrapper() -> None:
    base = nn.Linear(4, 3)
    adapter = LoRALinear(4, 3, rank=2)
    with torch.no_grad():
        adapter.in_proj.normal_(0.0, 0.2)
        adapter.out_proj.normal_(0.0, 0.2)

    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(5, 4)

    enabled_output = wrapper(x)
    merged_output = wrapper.merge_lora(inplace=False)(x)

    assert torch.allclose(enabled_output, merged_output, atol=1e-6, rtol=1e-5)


def test_disabled_wrapper_matches_base_output() -> None:
    base = nn.Linear(4, 3)
    adapter = LoRALinear(4, 3, rank=2)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(5, 4)

    wrapper.disable_lora()

    assert torch.equal(wrapper(x), base(x))


@pytest.mark.parametrize("freeze_base", [True, False])
def test_remove_and_merge_restore_base_requires_grad(freeze_base: bool) -> None:
    base = nn.Linear(4, 3)
    adapter = LoRALinear(4, 3, rank=2)
    expected = {name: param.requires_grad for name, param in base.named_parameters()}
    wrapper = LoRA(base, adapter, freeze_base=freeze_base)

    removed = wrapper.remove_lora(inplace=False)
    merged = wrapper.merge_lora(inplace=False)

    assert all(param.requires_grad == expected[name] for name, param in removed.named_parameters())
    assert all(param.requires_grad == expected[name] for name, param in merged.named_parameters())


def test_freeze_base_false_keeps_base_parameters_trainable() -> None:
    base = nn.Linear(4, 3)
    adapter = LoRALinear(4, 3, rank=2)

    LoRA(base, adapter, freeze_base=False)

    assert all(param.requires_grad for param in base.parameters())


def test_forward_preserves_input_gradient() -> None:
    base = nn.Linear(4, 3)
    adapter = LoRALinear(4, 3, rank=2)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)
    x = torch.randn(5, 4, requires_grad=True)

    wrapper(x).sum().backward()

    assert x.grad is not None
    assert any(param.grad is not None for param in adapter.parameters())


def test_recursive_enable_and_disable_across_nested_wrappers() -> None:
    first = LoRA(nn.Linear(4, 3), LoRALinear(4, 3, rank=2))
    second = LoRA(nn.Linear(3, 2), LoRALinear(3, 2, rank=2))
    model = nn.Sequential(first, second)

    disable_lora(model)

    assert not first.enabled
    assert not second.enabled

    enable_lora(model)

    assert first.enabled
    assert second.enabled


def test_inplace_merge_and_remove_preserve_original_require_grad_states() -> None:
    base = nn.Linear(4, 3)
    base.weight.requires_grad = False
    base.bias.requires_grad = True
    adapter = LoRALinear(4, 3, rank=2)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)

    merged = wrapper.merge_lora(inplace=True)

    assert merged is base
    assert base.weight.requires_grad is False
    assert base.bias.requires_grad is True

    removed = LoRA(base, LoRALinear(4, 3, rank=2)).remove_lora(inplace=True)

    assert removed is base


def test_transparent_root_wrapper_is_disabled_and_strippable() -> None:
    base = nn.Linear(4, 3)
    root = LoRA(base, None)
    x = torch.randn(5, 4)

    assert not root.enabled
    assert torch.equal(root(x), base(x))
    assert root.merge_lora(inplace=False) is not base
    assert root.remove_lora(inplace=False) is not base


def test_effective_weight_and_bias_properties() -> None:
    base = nn.Linear(4, 3)
    adapter = LoRALinear(4, 3, rank=2)
    with torch.no_grad():
        adapter.in_proj.normal_(0.0, 0.2)
        adapter.out_proj.normal_(0.0, 0.2)
    wrapper = LoRA(base, adapter, alpha=4.0, rank=2)

    assert torch.allclose(wrapper.weight, base.weight + wrapper.scale * adapter.weight)
    assert wrapper.bias is base.bias

    wrapper.disable_lora()

    assert torch.equal(wrapper.weight, base.weight)
