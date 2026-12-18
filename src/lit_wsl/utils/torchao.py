"""TorchAO config discovery and compatibility helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from lit_wsl.utils.dependencies import _TORCHAO_AVAILABLE

if TYPE_CHECKING or _TORCHAO_AVAILABLE:
    from torchao.core.config import AOBaseConfig


_SUPPORTED_TORCHAO_QAT_CONFIG_NAMES = (
    "Int4WeightOnlyConfig",
    "Int8DynamicActivationIntxWeightConfig",
    "IntxWeightOnlyConfig",
    "Float8DynamicActivationFloat8WeightConfig",
    "Float8DynamicActivationInt4WeightConfig",
)


def get_torchao_quantization_config(config_name: str) -> type[AOBaseConfig] | None:
    """Return a torchao quantization config class by public class name."""
    if not _TORCHAO_AVAILABLE:
        return None
    if not isinstance(config_name, str) or not config_name:
        raise ValueError("`config_name` must be a non-empty string.")

    from torchao import quantization as torchao_quantization
    from torchao.core.config import AOBaseConfig as TorchAOBaseConfig

    config_cls = getattr(torchao_quantization, config_name, None)
    if not isinstance(config_cls, type) or not issubclass(config_cls, TorchAOBaseConfig):
        return None
    return config_cls


def get_available_torchao_quantization_configs() -> dict[str, type[AOBaseConfig]]:
    """Return quantization config classes exported by the installed torchao."""
    if not _TORCHAO_AVAILABLE:
        return {}

    from torchao import quantization as torchao_quantization
    from torchao.core.config import AOBaseConfig as TorchAOBaseConfig

    return {
        name: config_cls
        for name in dir(torchao_quantization)
        if name.endswith("Config")
        and isinstance((config_cls := getattr(torchao_quantization, name, None)), type)
        and issubclass(config_cls, TorchAOBaseConfig)
    }


def get_supported_torchao_qat_configs() -> dict[str, type[AOBaseConfig]]:
    """Return torchao config classes supported by this package's QAT policy."""
    available = get_available_torchao_quantization_configs()
    return {name: available[name] for name in _SUPPORTED_TORCHAO_QAT_CONFIG_NAMES if name in available}


def infer_torchao_quantization_scheme(config: object) -> Literal["dynamic", "weight"] | None:
    """Infer a compatibility scheme label from a torchao config instance."""
    if config is None:
        return None

    config_name = type(config).__name__
    if "DynamicActivation" in config_name:
        return "dynamic"
    if "WeightOnly" in config_name:
        return "weight"
    return None
