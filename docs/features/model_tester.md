# ModelTester

`ModelTester` and `ModelTesterMixin` provide reusable pytest fixtures for Lightning model initialization, compilation, serialization, training, testing, and prediction.

## Basic pytest suite

```python
import pytest
import torch

from lit_wsl.testing import ModelTester, ModelTesterMixin


class TestMyModel(ModelTesterMixin[MyLightningModel, torch.Tensor]):
    @pytest.fixture()
    def model_tester(self) -> ModelTester[MyLightningModel, torch.Tensor]:
        return ModelTester(
            MyLightningModel,
            batch_size=2,
            num_samples=100,
            input_shape=(1, 32),
            output_shape=(1, 2),
        )
```

The concrete test class name must start with `Test`, and it must not define an `__init__` method.

## Inherited checks

`ModelTesterMixin` provides:

- `test_lightning_init`
- `test_lightning_compile`
- `test_lightning_save_load`
- `test_boring`

The boring test runs one training batch, one test batch, and one prediction batch with dummy generated data.

## Dummy data

`ModelTester` creates a dummy `LightningDataModule` using:

- `batch_size`
- `num_samples`
- `input_shape`
- `output_shape`
- Optional `collate_fn`

```python
tester = ModelTester(
    MyLightningModel,
    batch_size=4,
    num_samples=20,
    input_shape=(3, 64, 64),
    output_shape=(1,),
)

input_sample = tester.get_input_sample()
datamodule = tester.get_datamodule()
trainer = tester.trainer
```

## Compile configurations

Pass custom compile configurations to cover different Torch compilation modes:

```python
ModelTester(
    MyLightningModel,
    compile_options=[
        {"backend": "eager", "dynamic": False},
        {"backend": "inductor", "dynamic": False},
    ],
)
```

## Source

[ModelTester source](../../src/lit_wsl/testing/lightning_tester.py)
