from typing import Any, cast

import pytest
import torch

pytest.importorskip("torchao", reason="torchao is required for quantization tests")

from torchao.quantization import (
    Int4WeightOnlyConfig,
    Int8DynamicActivationIntxWeightConfig,
)
from torchao.quantization.granularity import PerGroup
from torchao.quantization.qat import QATStep

from lit_wsl.callbacks.quantization import QuantizationAwareTrainingCallback, QuantizationSettings
from lit_wsl.utils.torchao import (
    get_supported_torchao_qat_configs,
    get_torchao_quantization_config,
)


class _DummyLightningModule:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model


class _FuseableModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fused = False
        self.conv = torch.nn.Conv2d(3, 16, 3)
        self.linear = torch.nn.Linear(16, 4)

    def fuse_model(self) -> None:
        self.fused = True


class _ConvOnlyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 16, 3)


def test_concrete_quant_type_is_forwarded() -> None:
    quant_type = Int4WeightOnlyConfig(group_size=64)
    settings = QuantizationSettings(
        quant_type=quant_type,
        modules_to_not_convert=["lm_head", "model.layers.0"],
    )

    callback = QuantizationAwareTrainingCallback(settings=settings)

    assert callback.settings is settings
    assert callback.quant_type is quant_type
    assert callback.settings.modules_to_not_convert == ("lm_head", "model.layers.0")
    assert callback._create_base_config() is quant_type


def test_settings_are_forwarded() -> None:
    settings = QuantizationSettings(
        quant_type=Int4WeightOnlyConfig(group_size=64),
        apply_fuse_model=False,
        convert_on_fit_end=True,
    )

    callback = QuantizationAwareTrainingCallback(settings=settings)

    assert callback.settings is settings
    assert callback.quant_type is settings.quant_type
    assert callback.apply_fuse_model is False
    assert callback.convert_on_fit_end is True


def test_prepare_fuses_and_marks_model_prepared(monkeypatch: pytest.MonkeyPatch) -> None:
    quantize_calls: list[tuple[torch.nn.Module, Any, Any]] = []
    monkeypatch.setattr(
        "lit_wsl.callbacks.quantization.quantize_",
        lambda model, config, **kwargs: quantize_calls.append((model, config, kwargs["filter_fn"])),
    )

    callback = QuantizationAwareTrainingCallback(QuantizationSettings(quant_type=Int4WeightOnlyConfig(group_size=64)))
    model = _FuseableModel()
    module = _DummyLightningModule(model)

    callback.on_fit_start(trainer=cast(Any, None), pl_module=cast(Any, module))

    assert model.fused is True
    assert callback._prepared is True
    assert len(quantize_calls) == 1
    assert quantize_calls[0][0] is model
    assert quantize_calls[0][1].step == QATStep.PREPARE
    assert quantize_calls[0][2](torch.nn.Linear(2, 2), "model.linear") is True


@pytest.mark.parametrize(
    ("model", "modules_to_not_convert"),
    [
        (_ConvOnlyModel(), ()),
        (torch.nn.Sequential(torch.nn.Linear(4, 4)), ("0",)),
    ],
)
def test_prepare_rejects_models_without_eligible_linear_modules(
    monkeypatch: pytest.MonkeyPatch,
    model: torch.nn.Module,
    modules_to_not_convert: tuple[str, ...],
) -> None:
    monkeypatch.setattr(
        "lit_wsl.callbacks.quantization.quantize_",
        lambda *_args, **_kwargs: pytest.fail("quantize_ should not run without eligible modules"),
    )
    callback = QuantizationAwareTrainingCallback(
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            modules_to_not_convert=modules_to_not_convert,
        )
    )

    with pytest.raises(ValueError, match="eligible torch.nn.Linear"):
        callback.on_fit_start(
            trainer=cast(Any, None),
            pl_module=cast(Any, _DummyLightningModule(model)),
        )

    assert callback._prepared is False


def test_convert_on_fit_end(monkeypatch: pytest.MonkeyPatch) -> None:
    quantize_calls: list[tuple[torch.nn.Module, Any, Any]] = []
    monkeypatch.setattr(
        "lit_wsl.callbacks.quantization.quantize_",
        lambda model, config, **kwargs: quantize_calls.append((model, config, kwargs["filter_fn"])),
    )

    callback = QuantizationAwareTrainingCallback(
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            convert_on_fit_end=True,
        )
    )
    callback._prepared = True
    model = _FuseableModel()
    module = _DummyLightningModule(model)

    callback.on_fit_end(trainer=cast(Any, None), pl_module=cast(Any, module))

    assert not model.training
    assert callback._prepared is False
    assert len(quantize_calls) == 1
    assert quantize_calls[0][1].step == QATStep.CONVERT
    assert quantize_calls[0][2](torch.nn.Linear(2, 2), "model.linear") is True


def test_convert_is_skipped_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    quantize_calls: list[Any] = []
    monkeypatch.setattr(
        "lit_wsl.callbacks.quantization.quantize_",
        lambda _model, config, **_kwargs: quantize_calls.append(config),
    )

    callback = QuantizationAwareTrainingCallback(
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            convert_on_fit_end=False,
        )
    )
    callback._prepared = True

    callback.on_fit_end(trainer=cast(Any, None), pl_module=cast(Any, _DummyLightningModule(_FuseableModel())))

    assert quantize_calls == []


def test_int4_weight_only_config_is_supported() -> None:
    int4_dtype = getattr(torch, "int4", None)
    if int4_dtype is None:
        pytest.skip("torch.int4 is not available")

    callback = QuantizationAwareTrainingCallback(QuantizationSettings(quant_type=Int4WeightOnlyConfig(group_size=64)))

    config = callback._create_base_config()

    assert isinstance(config, Int4WeightOnlyConfig)
    assert config.group_size == 64


def test_concrete_float8_config_is_used() -> None:
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig

    quant_type = Float8DynamicActivationFloat8WeightConfig()
    callback = QuantizationAwareTrainingCallback(QuantizationSettings(quant_type=quant_type))

    assert callback._create_base_config() is quant_type


def test_module_exclusion_selectors() -> None:
    callback = QuantizationAwareTrainingCallback(
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            modules_to_not_convert=("lm_head", "model.layers.0", r"re:model\.head\..+"),
        )
    )
    linear = torch.nn.Linear(2, 2)

    assert callback._module_is_quantizable(linear, "lm_head") is False
    assert callback._module_is_quantizable(linear, "lm_head.weight") is False
    assert callback._module_is_quantizable(linear, "model.layers.0.attention") is False
    assert callback._module_is_quantizable(linear, "model.head.proj") is False
    assert callback._module_is_quantizable(linear, "model.layers.1.attention") is True
    assert callback._module_is_quantizable(torch.nn.Conv2d(2, 2, 3), "model.conv") is False


def test_string_quant_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="String-based quantization types"):
        QuantizationSettings(quant_type=cast(Any, "int4_weight_only"))


def test_wrong_quant_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="AOBaseConfig"):
        QuantizationSettings(quant_type=cast(Any, object()))


@pytest.mark.parametrize("selector", ["", 1])
def test_invalid_module_selector_is_rejected(selector: Any) -> None:
    with pytest.raises(ValueError, match="Module selectors"):
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            modules_to_not_convert=(selector,),
        )


def test_invalid_module_regex_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid module regex"):
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            modules_to_not_convert=("re:[",),
        )


def test_torchao_config_lookup_returns_available_configs() -> None:
    int4_config = get_torchao_quantization_config("Int4WeightOnlyConfig")
    int8_dynamic_config = get_torchao_quantization_config("Int8DynamicActivationIntxWeightConfig")

    assert int4_config is Int4WeightOnlyConfig
    assert int8_dynamic_config is Int8DynamicActivationIntxWeightConfig
    assert get_torchao_quantization_config("MissingConfig") is None


def test_supported_qat_config_discovery_includes_int4_and_int8_dynamic() -> None:
    supported = get_supported_torchao_qat_configs()

    assert "Int4WeightOnlyConfig" in supported
    assert "Int8DynamicActivationIntxWeightConfig" in supported


def test_int8_dynamic_intx_config_is_supported() -> None:
    int4_dtype = getattr(torch, "int4", torch.int8)
    quant_type = Int8DynamicActivationIntxWeightConfig(
        weight_dtype=int4_dtype,
        weight_granularity=PerGroup(32),
    )

    callback = QuantizationAwareTrainingCallback(QuantizationSettings(quant_type=quant_type))

    assert callback._create_base_config() is quant_type


def test_settings_instance_is_required() -> None:
    with pytest.raises(TypeError, match="`settings` must be"):
        QuantizationAwareTrainingCallback(cast(Any, object()))


def test_quant_type_is_required() -> None:
    with pytest.raises(ValueError, match="`quant_type` is required"):
        QuantizationSettings(quant_type=cast(Any, None))


def test_prepare_failure_keeps_state_unprepared(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_quantize(*_args, **_kwargs) -> None:
        raise RuntimeError("prepare failed")

    monkeypatch.setattr("lit_wsl.callbacks.quantization.quantize_", fail_quantize)
    callback = QuantizationAwareTrainingCallback(QuantizationSettings(quant_type=Int4WeightOnlyConfig()))

    with pytest.raises(RuntimeError, match="prepare failed"):
        callback.on_fit_start(
            trainer=cast(Any, None),
            pl_module=cast(Any, _DummyLightningModule(_FuseableModel())),
        )

    assert callback._prepared is False


def test_convert_failure_keeps_state_prepared(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_quantize(*_args, **_kwargs) -> None:
        raise RuntimeError("convert failed")

    monkeypatch.setattr("lit_wsl.callbacks.quantization.quantize_", fail_quantize)
    callback = QuantizationAwareTrainingCallback(
        QuantizationSettings(
            quant_type=Int4WeightOnlyConfig(),
            convert_on_fit_end=True,
        )
    )
    callback._prepared = True

    with pytest.raises(RuntimeError, match="convert failed"):
        callback.on_fit_end(
            trainer=cast(Any, None),
            pl_module=cast(Any, _DummyLightningModule(_FuseableModel())),
        )

    assert callback._prepared is True


def test_invalid_model_type_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lit_wsl.callbacks.quantization.quantize_", lambda *_args: None)
    callback = QuantizationAwareTrainingCallback(QuantizationSettings(quant_type=Int4WeightOnlyConfig()))

    with pytest.raises(TypeError, match="torch.nn.Module"):
        callback.on_fit_start(
            trainer=cast(Any, None),
            pl_module=cast(Any, _DummyLightningModule(cast(torch.nn.Module, object()))),
        )
