"""Utilities for enabling quantization-aware training (QAT)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Literal

from lightning import Callback, LightningModule, Trainer
from lightning_utilities.core.imports import RequirementCache, requires
import torch

from lit_wsl.utils.dependencies import _TORCHAO, _TORCHAO_AVAILABLE, _TORCHAO_DEPENDENCY
from lit_wsl.utils.torchao import infer_torchao_quantization_scheme

if TYPE_CHECKING or _TORCHAO_AVAILABLE:
    from torchao.core.config import AOBaseConfig
    from torchao.quantization.qat import QATConfig, QATStep
    from torchao.quantization.quant_api import quantize_


QuantizationScheme = Literal["dynamic", "weight"]


@dataclass
class QuantizationSettings:
    """Settings for quantization-aware training callbacks.

    Args:
        quant_type: Concrete torchao AOBaseConfig used for quantization.
        modules_to_not_convert: Exact, dotted-prefix, or re:-prefixed regex module selectors.
        apply_fuse_model: Call ``fuse_model()`` before QAT prepare when available.
        convert_on_fit_end: Convert QAT model to quantized modules at fit end.
        scheme: Optional compatibility label for the quantization workflow. Inferred
            from ``quant_type`` when omitted: dynamic or weight-only configs map to
            ``dynamic`` or ``weight`` respectively.
        backend: Deprecated compatibility metadata. TorchAO owns backend/kernel
            selection and this value is not passed to torchao.
    """

    quant_type: AOBaseConfig
    modules_to_not_convert: tuple[str, ...] | list[str] = ()
    apply_fuse_model: bool = True
    convert_on_fit_end: bool = False
    scheme: QuantizationScheme | None = None
    backend: str = "fbgemm"

    def __post_init__(self) -> None:
        """Validate and normalize quantization settings."""
        if isinstance(self.modules_to_not_convert, list):
            self.modules_to_not_convert = tuple(self.modules_to_not_convert)
        elif self.modules_to_not_convert is not None and not isinstance(self.modules_to_not_convert, tuple):
            raise TypeError("`modules_to_not_convert` must be a list or tuple of strings.")

        if self.modules_to_not_convert is not None:
            for selector in self.modules_to_not_convert:
                if not isinstance(selector, str) or not selector:
                    raise ValueError("Module selectors must be non-empty strings.")
                if selector.startswith("re:"):
                    try:
                        re.compile(selector.removeprefix("re:"))
                    except re.error as error:
                        raise ValueError(f"Invalid module regex selector {selector!r}: {error}") from error

        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("`backend` must be a non-empty string.")
        if self.scheme not in (None, "dynamic", "weight"):
            raise ValueError("Unsupported `scheme`. Supported values are 'dynamic', 'weight', or None.")

        if self.quant_type is None:
            raise ValueError("`quant_type` is required. Pass a concrete torchao AOBaseConfig instance.")
        if isinstance(self.quant_type, str):
            raise TypeError("String-based quantization types are not supported. Pass a torchao AOBaseConfig instance.")
        if self.quant_type is not None:
            from torchao.core.config import AOBaseConfig as TorchAOBaseConfig

            if not isinstance(self.quant_type, TorchAOBaseConfig):
                raise TypeError(
                    f"`quant_type` must be an torchao AOBaseConfig instance, got {type(self.quant_type).__name__}."
                )

        inferred_scheme = infer_torchao_quantization_scheme(self.quant_type)
        if self.scheme is None:
            self.scheme = inferred_scheme
        elif inferred_scheme is not None and self.scheme != inferred_scheme:
            raise ValueError(
                f"`scheme={self.scheme!r}` conflicts with quant_type "
                f"{type(self.quant_type).__name__}, which is {inferred_scheme!r}."
            )

    def get_apply_tensor_subclass(self) -> AOBaseConfig:
        """Return the concrete torchao quantization config."""
        return self.quant_type


class QuantizationAwareTrainingCallback(Callback):
    """Enable torchao quantization-aware training from one settings object.

    ``QuantizationSettings.quant_type`` is the authoritative torchao configuration.
    It must be a concrete ``torchao.core.config.AOBaseConfig`` instance, not a string
    and not a callback option. The callback owns Lightning lifecycle behavior:

    - ``on_fit_start`` applies ``QATConfig(base_config, step=QATStep.PREPARE)``.
    - ``on_fit_end`` optionally applies ``QATStep.CONVERT``.
    - ``modules_to_not_convert`` skips exact module names, dotted prefixes, or
      ``re:``-prefixed regex patterns.

    Supported QAT base configs differ between torchao releases. Use
    ``lit_wsl.utils.torchao.get_supported_torchao_qat_configs()`` to discover
    configs supported by this package's compatibility policy, or
    ``lit_wsl.utils.torchao.get_available_torchao_quantization_configs()`` for
    every config exported by the installed torchao version.

    Common torchao 0.18.0 choices:

    - ``Int4WeightOnlyConfig(group_size=32)``: int4 weight-only QAT.
    - ``Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4,
      weight_granularity=PerGroup(32))``: int8 dynamic activations with int4 weights.
    - ``IntxWeightOnlyConfig(weight_dtype=torch.int4,
      granularity=PerGroup(32))``: intx weight-only QAT.
    - ``Float8DynamicActivationFloat8WeightConfig(...)``: float8 dynamic activation
      and float8 weight QAT on hardware supported by torchao.

    ``Int8DynamicActivationInt8WeightConfig`` and ``Int8WeightOnlyConfig`` are
    valid inference configurations, but torchao 0.18.0 does not infer matching
    fake-quantization configs for them through ``QATConfig(base_config=...)``.
    Use ``Int8DynamicActivationIntxWeightConfig`` for int8-dynamic QAT.

    Args:
        settings: Callback-specific quantization settings. Pass the concrete torchao
            AOBaseConfig through ``QuantizationSettings.quant_type``.

    Example:
        .. code-block:: python

            from torchao.quantization import Int4WeightOnlyConfig

            settings = QuantizationSettings(
                quant_type=Int4WeightOnlyConfig(group_size=32),
                modules_to_not_convert=("lm_head",),
                convert_on_fit_end=True,
            )
            callback = QuantizationAwareTrainingCallback(settings=settings)
    """

    @requires(_TORCHAO)
    def __init__(self, settings: QuantizationSettings) -> None:
        super().__init__()

        if not isinstance(settings, QuantizationSettings):
            raise TypeError("`settings` must be a QuantizationSettings instance.")

        self.settings = settings
        self.quant_type = settings.quant_type
        self.scheme = settings.scheme
        self.backend = settings.backend
        self.modules_to_not_convert = settings.modules_to_not_convert
        self.apply_fuse_model = settings.apply_fuse_model
        self.convert_on_fit_end = settings.convert_on_fit_end
        self._prepared = False

    def _create_base_config(self) -> AOBaseConfig:
        """Return the concrete torchao base quantization config."""
        return self.settings.quant_type

    def _is_module_excluded(self, fqn: str) -> bool:
        """Return whether a fully qualified module name matches an exclusion selector."""
        for selector in self.modules_to_not_convert or ():
            if (
                (selector.startswith("re:") and re.fullmatch(selector.removeprefix("re:"), fqn))
                or fqn == selector
                or fqn.startswith(f"{selector}.")
            ):
                return True
        return False

    def _module_is_quantizable(self, module: torch.nn.Module, fqn: str) -> bool:
        """Return whether torchao should quantize a module in this model."""
        return isinstance(module, torch.nn.Linear) and not self._is_module_excluded(fqn)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Prepare model for quantization-aware training."""
        del trainer

        self._prepared = False
        model = pl_module.model
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Expected `pl_module.model` to be a torch.nn.Module for quantization.")

        base_config = self._create_base_config()

        fuse_model = getattr(model, "fuse_model", None)
        if self.apply_fuse_model and callable(fuse_model):
            fuse_model()

        qat_prepare_config = QATConfig(base_config, step=QATStep.PREPARE)
        quantize_(model, qat_prepare_config, filter_fn=self._module_is_quantizable)

        self._prepared = True

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Optionally convert QAT model to quantized inference modules."""
        del trainer
        if not self.convert_on_fit_end or not self._prepared:
            return

        base_config = self._create_base_config()

        model = pl_module.model
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Expected `pl_module.model` to be a torch.nn.Module for quantization.")
        eval_fn = getattr(model, "eval", None)
        if callable(eval_fn):
            eval_fn()

        qat_convert_config = QATConfig(base_config, step=QATStep.CONVERT)
        quantize_(model, qat_convert_config, filter_fn=self._module_is_quantizable)
        self._prepared = False
