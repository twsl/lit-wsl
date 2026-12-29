# lit-wsl

Reusable PyTorch Lightning components for training workflows, data loading, weight migration, profiling, and model testing.

## Installation

```bash
python -m pip install lit-wsl
```

With `uv`:

```bash
uv add lit-wsl
```

Optional component groups use extras:

```bash
uv add "lit-wsl[hf]"       # Hugging Face weights
uv add "lit-wsl[optimize]" # torchao quantization
uv add "lit-wsl[vision]"   # torchvision transforms and tensor types
```

## Start with a workflow

- [Browse all features](features/index.md)
- [Build on Base Lightning Module](features/base_lightning_module.md)
- [Map incompatible checkpoint weights](features/weight_mapper.md)
- [Run LoRA fine-tuning](features/lora_finetuning.md)
- [Test a Lightning model](features/model_tester.md)

The [API reference](api/lit_wsl/README.md) documents public and supporting symbols. The [example notebook](notebooks/index.md) provides an executable weight-mapping workflow.
