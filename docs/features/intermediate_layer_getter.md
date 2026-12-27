# IntermediateLayerGetter

`IntermediateLayerGetter` wraps a PyTorch module and captures outputs from named submodules during forward pass.

## Basic usage

```python
import torch
from torchvision.models import resnet18

from lit_wsl.utils.intermediate_layer_getter import IntermediateLayerGetter

model = resnet18()
layer_getter = IntermediateLayerGetter(
    model,
    return_layers={"layer2": "feat1", "layer4": "feat2"},
    keep_output=True,
)

x = torch.randn(1, 3, 224, 224)
intermediate_outputs, final_output = layer_getter(x)

print(intermediate_outputs["feat1"].shape)
print(intermediate_outputs["feat2"].shape)
print(final_output.shape)
```

## Nested modules

Module names can use dotted paths:

```python
layer_getter = IntermediateLayerGetter(
    model,
    return_layers={"backbone.encoder.layer1": "encoder_layer1"},
)
```

Each key in `return_layers` is the current module path. Each value is the key used in the returned `OrderedDict`.

## Repeated calls

If a selected module executes more than once, the result becomes a list containing each output:

- One execution: tensor
- Two executions: list of two tensors
- Further executions: appended to the same list

Hooks are removed after the wrapped forward pass completes.

## Return final output

Set `keep_output=False` to omit the final model output:

```python
layer_getter = IntermediateLayerGetter(
    model,
    return_layers={"layer4": "final_features"},
    keep_output=False,
)

intermediate_outputs, model_output = layer_getter(x)
assert model_output is None
```

## Source

[IntermediateLayerGetter source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/utils/intermediate_layer_getter.py)
