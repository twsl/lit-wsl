# Pretrained Weights

`lit_wsl.data.weights` standardizes pretrained-weight URLs, transforms, metadata, and state-dict loading. Define an application-specific `WeightsEnum` and pass one member to models that accept weights.

## URL-backed weights

```python
from lit_wsl.data.weights import Weights, WeightsEnum


class DemoWeights(WeightsEnum):
    DEFAULT = Weights(
        url="https://example.com/model.pt",
        transforms=lambda image: image,
        meta={"classes": 2},
    )


weights = DemoWeights.verify("DemoWeights.DEFAULT")
state_dict = weights.get_state_dict(
    progress=True,
    weights_only=True,
)
```

`WeightsEnum.verify()` accepts `None`, an instance, or a string in `EnumName.Member` or member-only form. Invalid types or names raise an exception instead of silently selecting a default.

`Weights.get_state_dict()` is implemented by `WeightsEnum` and delegates to `torch.hub.load_state_dict_from_url()`. URL, transform factory, and metadata remain available through enum properties.

## Hugging Face weights

Install the Hugging Face extra:

```bash
uv add "lit-wsl[hf]"
```

```python
from lit_wsl.data.weights import HuggingFaceWeights, HuggingFaceWeightsEnum


class DemoHFWeights(HuggingFaceWeightsEnum):
    DEFAULT = HuggingFaceWeights(
        organization="example",
        repo_name="model",
        filename="pytorch_model.bin",
        meta={"revision": "main"},
    )


weights = DemoHFWeights.DEFAULT
print(weights.value.repo_id)  # example/model
state_dict = weights.get_state_dict(
    cache_dir=".cache/huggingface",
)
```

Hugging Face weights download through `hf_hub_download`, then load the returned file with `torch.load(..., weights_only=True)` by default. Pass `weights_only=False` only for a trusted legacy artifact that requires full pickle loading. `additional_files` can fetch supporting artifacts into the same local directory. Authentication and download caching follow Hugging Face Hub configuration.

## Base Lightning integration

```python
from lit_wsl.models import BaseLightningModule

module = BaseLightningModule(
    model=model,
    loss_fn=loss_fn,
    weights=DemoWeights.DEFAULT,
    progress=True,
)
```

`BaseLightningModule` expects the loaded mapping to match its `model` state dictionary exactly. Loading is strict and occurs during construction. Pretrained weights take precedence over regular initialization.

The `transforms` field on a weight definition is metadata and not selected automatically by `BaseLightningModule`; wire preprocessing explicitly through [Transforms and Augmentations](transforms_and_augmentations.md).

## Initialization without pretrained weights

```python
from lit_wsl.data.weights.initializer import WeightInitMethod

module = BaseLightningModule(
    model=model,
    loss_fn=loss_fn,
    weight_init_type=WeightInitMethod.KAIMING,
)
```

`WeightInitializer` supports constant, Xavier, normal, uniform, and Kaiming methods. Pass `weight_init_type=None` when the model constructor already initialized weights and no additional initialization is wanted.

## Limitations

- URL and Hugging Face downloads require network access unless cached.
- Hugging Face types require `lit-wsl[hf]`.
- Weight state must match the target model without key adaptation; use [Weight Mapper](weight_mapper.md) and [Weight Renamer](weight_renamer.md) when architectures differ.
- Tests validate enum, URL, metadata, and equality behavior; network success depends on the declared remote artifact.

## Related APIs

- [Base Lightning Module](base_lightning_module.md)
- [Weight Mapper](weight_mapper.md)
- [Weight Renamer](weight_renamer.md)
