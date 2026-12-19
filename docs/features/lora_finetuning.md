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

## Checkpoint behavior

The callback stores LoRA rank, alpha, dropout, target patterns, target types, freezing, gradient checkpointing, and adapter-only settings in callback checkpoint state. This allows the callback configuration to be restored on Lightning checkpoint resume.

## Source

[LoRAFinetuning source](../../src/lit_wsl/callbacks/finetuning/lora.py)
