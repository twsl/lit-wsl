# QuantizationAwareTrainingCallback

`QuantizationAwareTrainingCallback` prepares a model for torchao quantization-aware training and optionally converts it to quantized inference modules at fit end.

## Installation

```bash
uv add "lit-wsl[optimize]"
```

The `optimize` extra installs torchao.

## Basic usage

```python
from lightning import Trainer
from torchao.quantization import Int4WeightOnlyConfig

from lit_wsl.callbacks import (
    QuantizationAwareTrainingCallback,
    QuantizationSettings,
)

settings = QuantizationSettings(
    quant_type=Int4WeightOnlyConfig(group_size=32),
    modules_to_not_convert=("lm_head",),
    apply_fuse_model=True,
    convert_on_fit_end=True,
)

trainer = Trainer(
    callbacks=[QuantizationAwareTrainingCallback(settings=settings)],
)
trainer.fit(model, datamodule=datamodule)
```

The callback prepares torchao quantization at fit start. With `convert_on_fit_end=True`, it calls the conversion step after fitting.

## Module exclusions

`modules_to_not_convert` accepts:

- Exact module names
- Dotted prefixes
- Regex patterns prefixed with `re:`

```python
settings = QuantizationSettings(
    quant_type=Int4WeightOnlyConfig(group_size=32),
    modules_to_not_convert=(
        "lm_head",
        "classifier",
        r"re:^encoder\.blocks\.(0|1)\..*$",
    ),
)
```

## Model requirements

The Lightning module must expose `.model` as a `torch.nn.Module`. Only `torch.nn.Linear` modules are currently selected for quantization by the callback. The callback raises `ValueError` before preparation when no Linear module remains after applying `modules_to_not_convert`; it does not silently run a no-op QAT phase. Models with `fuse_model()` can be fused before preparation when `apply_fuse_model=True`.

## Supported configuration discovery

Use the torchao configuration helpers to discover supported configurations:

```python
from lit_wsl.utils.torchao import (
    get_available_torchao_quantization_configs,
    get_supported_torchao_qat_configs,
)

print(get_supported_torchao_qat_configs())
print(get_available_torchao_quantization_configs())
```

## Source

[QuantizationAwareTrainingCallback source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/callbacks/quantization.py)
