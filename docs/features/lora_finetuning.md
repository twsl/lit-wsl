# LoRA Fine-tuning

`LoRAFinetuning` injects low-rank adapters into selected PyTorch modules during Lightning fine-tuning. It freezes the base model, replaces compatible modules with LoRA wrappers, and preserves checkpoint configuration.

## Basic usage

```python
from lightning import Trainer

from lit_wsl.callbacks import LoRAFinetuning, LoRASettings

settings = LoRASettings(
    rank=16,
    alpha=32.0,
    dropout=0.1,
    target_modules=[r".*attn.*", r".*mlp.*"],
    target_module_types=["Linear", "Conv2d"],
    freeze_base=True,
    save_adapter_only=True,
)

trainer = Trainer(
    callbacks=[LoRAFinetuning(settings=settings)],
)
trainer.fit(model, datamodule=datamodule)
```

The callback expects the Lightning module to expose a `.model` attribute containing the module tree. It also supports the Lightning module itself when no separate `.model` attribute exists.

## Target selection

`target_modules` is a list of regular expressions matched against fully qualified module names:

```python
LoRASettings(
    target_modules=[r"^encoder\..*", r".*attention\.(q_proj|v_proj)$"],
    target_module_types=["Linear"],
)
```

Supported target types:

- `Conv1d`
- `Conv2d`
- `ConvTranspose2d`
- `Linear`
- `Embedding`
- `MultiheadAttention`

Set `include_attention=True` to add `Linear` and `MultiheadAttention` automatically.

## Training options

```python
settings = LoRASettings(
    rank=8,
    alpha=16.0,
    dropout=0.05,
    target_modules=[r".*"],
    target_module_types=["Linear"],
    gradient_checkpointing=True,
    freeze_base=True,
    save_adapter_only=True,
)

callback = LoRAFinetuning(
    settings=settings,
    unfreeze_backbone_at_epoch=0,
)
```

Set `gradient_checkpointing=True` for models that expose `gradient_checkpointing_enable()`. Set `save_adapter_only=True` to persist adapter state and LoRA configuration instead of the full base model state.

## Direct adapter use

Construct adapters directly when a Lightning callback is not required:

```python
from torch import nn

from lit_wsl.modules.lora import LoRA, LoRALinear, disable_lora, enable_lora

base = nn.Linear(8, 4)
adapter = LoRALinear(8, 4, rank=2)
model = LoRA(base, adapter, alpha=4.0, rank=2, freeze_base=True)

output = model(input_tensor)
disable_lora(model)
base_output = model(input_tensor)
enable_lora(model)
```

`LoRA` freezes base parameters by default and returns the base output plus `alpha / rank` times the adapter output. `freeze_base=False` keeps base parameters trainable. The free functions recursively enable or disable wrappers in a nested module tree.

Use `merge_lora()` to permanently fold adapter weights into the base architecture or `remove_lora()` to strip wrappers without applying their delta:

```python
merged_model = model.merge_lora(inplace=False)
unadapted_model = model.remove_lora(inplace=False)
```

With `inplace=False`, the original wrapped model remains available. With `inplace=True`, the base module is modified and returned. Both operations restore each base parameter's original `requires_grad` state.

Available adapters mirror supported callback targets: `LoRALinear`, `LoRAEmbedding`, `LoRAConv1d`, `LoRAConv2d`, `LoRAConvTranspose2d`, and `LoRAMultiheadAttention`.

## Checkpoint behavior

The callback stores LoRA rank, alpha, dropout, target patterns, target types, freezing, gradient checkpointing, and adapter-only settings in callback checkpoint state. This allows the callback configuration to be restored on Lightning checkpoint resume.

## Source

[LoRAFinetuning source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/callbacks/finetuning/lora.py)
