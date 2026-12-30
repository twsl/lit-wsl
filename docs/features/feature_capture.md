# FeatureCapture

`FeatureCapture` captures final and intermediate outputs from named PyTorch submodules during a single forward pass.

## Basic usage

Use `FeatureCapture.from_layers` when mapping dotted module paths directly to output names:

```python
import torch
from torchvision.models import resnet18

from lit_wsl.utils import FeatureCapture

model = resnet18()
capture = FeatureCapture.from_layers({"layer2": "feat1", "layer4": "feat2"})

x = torch.randn(1, 3, 224, 224)
features, final_output = capture(model, x)

print(features["feat1"].shape)
print(features["feat2"].shape)
print(final_output.shape)
```

## Nested modules and `FeatureRef`

Use `FeatureRef` for full control over dotted paths, final output selection (`module_path="."`), repeated calls, and post-processing extractors:

```python
from lit_wsl.utils import FeatureCapture, FeatureRef

capture = FeatureCapture(
    [
        FeatureRef("encoder_layer1", "backbone.encoder.layer1"),
        FeatureRef("last_block", "recurrent_block", call_selection="last"),
        FeatureRef("logits", module_path=".", extractor=lambda out: out["logits"]),
    ]
)

features, final_output = capture(model, x)
```

## Repeated calls

If a hooked module executes more than once during a forward pass, `call_selection` controls what is returned:

- `"all"` (default): returns the single output if called once, or a list of all outputs if called multiple times.
- `"first"`: returns only the first output.
- `"last"`: returns only the last output.

Forward hooks are always removed after the forward pass completes, including when an exception is raised.

## Custom invocations

Use `capture.invoke(model, invocation)` when the model call is already encapsulated in a callable (such as `lit_wsl.distillation.ModelInvocation`):

```python
features, output = capture.invoke(model, lambda m: m(x, mask=mask))
```

## Source

[FeatureCapture source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/utils/feature_capture.py)
