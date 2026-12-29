from typing import Any, cast

import pytest
import torch
from torch import nn

from lit_wsl.callbacks.finetuning.lora import LoRAFinetuning, LoRASettings
from lit_wsl.modules.lora import LoRA


class _DummyLightningModule:
    def __init__(self, model: nn.Module) -> None:
        self.model = model


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rank": 0}, "positive integer"),
        ({"rank": 1.5}, "positive integer"),
        ({"alpha": float("inf")}, "finite non-negative"),
        ({"dropout": 1.5}, "between 0 and 1"),
        ({"target_modules": [1]}, "non-empty strings"),
        ({"target_modules": ["["]}, "invalid target_modules"),
        ({"target_module_types": ["Unknown"]}, "unsupported target_module_types"),
    ],
)
def test_lora_settings_reject_invalid_values(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LoRASettings(**kwargs)


def test_include_attention_adds_supported_types() -> None:
    settings = LoRASettings(include_attention=True)

    assert "Linear" in settings.target_module_types
    assert "MultiheadAttention" in settings.target_module_types


def test_fit_setup_injects_once_and_freezes_base() -> None:
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Linear(8, 4))
    pl_module = _DummyLightningModule(model)
    callback = LoRAFinetuning(
        LoRASettings(
            rank=2,
            alpha=8.0,
            target_modules=[r"^0$"],
            target_module_types=["Conv2d"],
        )
    )

    callback.setup(cast(Any, None), cast(Any, pl_module), "fit")
    first_wrapper = model[0]
    callback.setup(cast(Any, None), cast(Any, pl_module), "fit")

    assert isinstance(first_wrapper, LoRA)
    assert sum(isinstance(module, LoRA) for module in model.modules()) == 1
    assert all(param.requires_grad is False for param in first_wrapper.module.parameters())
    assert first_wrapper.lora_module is not None
    assert all(param.requires_grad for param in first_wrapper.lora_module.parameters())


def test_validate_setup_does_not_inject() -> None:
    model = nn.Sequential(nn.Conv2d(3, 8, 3))
    callback = LoRAFinetuning(LoRASettings(target_modules=[r"^0$"]))

    callback.setup(cast(Any, None), cast(Any, _DummyLightningModule(model)), "validate")

    assert isinstance(model[0], nn.Conv2d)
    assert callback._lora_applied is False


def test_freeze_base_false_keeps_base_parameters_trainable() -> None:
    model = nn.Linear(8, 4)
    callback = LoRAFinetuning(
        LoRASettings(rank=4, target_modules=[r"^$|.*"], target_module_types=["Linear"], freeze_base=False)
    )

    pl_module = _DummyLightningModule(model)
    callback.freeze_before_training(cast(Any, pl_module))

    assert isinstance(pl_module.model, LoRA)
    assert all(param.requires_grad for param in pl_module.model.module.parameters())


def test_grouped_conv_with_incompatible_rank_is_skipped() -> None:
    model = nn.Conv2d(8, 8, 3, groups=4)
    callback = LoRAFinetuning(LoRASettings(rank=3, target_modules=[r"^$|.*"], target_module_types=["Conv2d"]))

    assert callback._inject_lora(model) == 0
    assert isinstance(model, nn.Conv2d)


def test_adapter_only_checkpoint_keeps_only_lora_module_keys() -> None:
    model = nn.Sequential(nn.Linear(8, 4), nn.MultiheadAttention(8, 2))
    callback = LoRAFinetuning(
        LoRASettings(
            rank=4,
            target_modules=[r"^0$|^1$"],
            target_module_types=["Linear", "MultiheadAttention"],
            save_adapter_only=True,
        )
    )
    callback.freeze_before_training(cast(Any, _DummyLightningModule(model)))
    checkpoint = {"state_dict": model.state_dict()}

    callback.on_save_checkpoint(cast(Any, None), cast(Any, _DummyLightningModule(model)), checkpoint)

    assert checkpoint["state_dict"]
    assert all("lora_module" in key.split(".") for key in checkpoint["state_dict"])
    assert "lora_settings" in checkpoint


def test_save_adapter_only_false_does_not_modify_checkpoint() -> None:
    checkpoint = {"state_dict": {"base.weight": torch.ones(1)}}
    callback = LoRAFinetuning(LoRASettings(save_adapter_only=False))

    callback.on_save_checkpoint(cast(Any, None), cast(Any, object()), checkpoint)

    assert checkpoint == {"state_dict": {"base.weight": torch.ones(1)}}


def test_callback_state_round_trip_restores_settings_and_allows_reinjection() -> None:
    callback = LoRAFinetuning(
        LoRASettings(
            rank=8,
            alpha=16.0,
            dropout=0.2,
            gradient_checkpointing=True,
            save_adapter_only=True,
            target_modules=[r"projector"],
            target_module_types=["Linear"],
        )
    )
    callback._lora_applied = True

    state = callback.state_dict()
    restored = LoRAFinetuning()
    restored.load_state_dict(state)

    assert restored._lora_applied is False
    assert restored.settings.rank == 8
    assert restored.settings.alpha == 16.0
    assert restored.settings.dropout == 0.2
    assert restored.settings.target_modules == [r"projector"]
    assert restored.settings.target_module_types == ["Linear"]
    assert restored.settings.gradient_checkpointing is True
    assert restored.settings.save_adapter_only is True

    restored.settings.target_modules = [r"^$|.*"]
    reinjection_pl_module = _DummyLightningModule(nn.Linear(8, 8))
    restored.freeze_before_training(cast(Any, reinjection_pl_module))

    assert isinstance(reinjection_pl_module.model, LoRA)


def test_injects_supported_module_types() -> None:
    model = nn.Sequential(
        nn.Conv1d(8, 8, 3),
        nn.Conv2d(8, 8, 3),
        nn.ConvTranspose2d(8, 8, 3),
        nn.Linear(8, 8),
        nn.Embedding(20, 8),
        nn.MultiheadAttention(8, 2),
    )
    callback = LoRAFinetuning(
        LoRASettings(
            rank=2,
            target_modules=[r".*"],
            target_module_types=["Conv1d", "Conv2d", "ConvTranspose2d", "Linear", "Embedding", "MultiheadAttention"],
        )
    )

    num_adapted = callback._inject_lora(model)

    assert num_adapted == 6
    assert sum(isinstance(module, LoRA) for module in model.modules()) == 6


def test_root_linear_is_wrapped() -> None:
    model = nn.Linear(8, 4)
    pl_module = _DummyLightningModule(model)
    callback = LoRAFinetuning(LoRASettings(rank=4, target_modules=[r"^$|.*"], target_module_types=["Linear"]))

    callback.freeze_before_training(cast(Any, pl_module))

    assert isinstance(pl_module.model, LoRA)
    assert all(param.requires_grad is False for param in pl_module.model.module.parameters())


def test_small_module_is_skipped() -> None:
    model = nn.Sequential(nn.Linear(2, 3))
    callback = LoRAFinetuning(LoRASettings(rank=4, target_modules=[r".*"], target_module_types=["Linear"]))

    assert callback._inject_lora(model) == 0
    assert isinstance(model[0], nn.Linear)


@pytest.mark.parametrize(
    ("module", "module_type"),
    [
        (nn.Conv1d(8, 8, 3, groups=4), "Conv1d"),
        (nn.ConvTranspose2d(8, 8, 3, groups=4), "ConvTranspose2d"),
    ],
)
def test_grouped_conv1d_and_convtranspose_incompatible_rank_is_skipped(module: nn.Module, module_type: str) -> None:
    callback = LoRAFinetuning(LoRASettings(rank=3, target_modules=[r"^$|.*"], target_module_types=[module_type]))

    assert callback._inject_lora(module) == 0
    assert not isinstance(module, LoRA)


def test_gradient_checkpointing_is_enabled_when_supported() -> None:
    class GradientCheckpointModel(nn.Linear):
        def __init__(self) -> None:
            super().__init__(8, 4)
            self.checkpointing_enabled = False

        def gradient_checkpointing_enable(self) -> None:
            self.checkpointing_enabled = True

    model = GradientCheckpointModel()
    pl_module = _DummyLightningModule(model)
    callback = LoRAFinetuning(
        LoRASettings(
            rank=2,
            target_modules=[r"no-match"],
            target_module_types=["Linear"],
            gradient_checkpointing=True,
        )
    )

    callback.freeze_before_training(cast(Any, pl_module))

    assert model.checkpointing_enabled is True
