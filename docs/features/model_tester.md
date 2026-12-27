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

## Emulated distributed execution

`EmulatedDDPStrategy` has the same constructor interface as Lightning's `DDPStrategy`. Pass it to `Trainer` normally; no separate worker function or runner is required. To emulate four ranks on one GPU, repeat the physical device in DDP's existing `parallel_devices` argument:

```python
import torch

from lightning import Trainer

from lit_wsl.testing import EmulatedDDPStrategy


physical_device = torch.device("cuda", 0)
strategy = EmulatedDDPStrategy(parallel_devices=[physical_device] * 4)
trainer = Trainer(
    accelerator="gpu",
    devices=1,
    strategy=strategy,
    max_steps=1,
    logger=False,
    enable_checkpointing=False,
)

trainer.fit(model, train_dataloaders=dataloader)

assert trainer.world_size == 4
```

The same pattern works on CPU with `[torch.device("cpu")] * 4`. Repeated entries represent virtual ranks; they must all identify one physical device. `ModelTester` accepts the strategy without special handling:

```python
tester = ModelTester(MyLightningModel)
strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)
trainer = tester.get_trainer(accelerator="cpu", devices=1, strategy=strategy)
trainer.fit(tester.create_model(), datamodule=tester.get_datamodule())
```

Internally, Lightning's launcher creates one independent Trainer/model copy per virtual rank and executes those copies cooperatively. Only one rank owns the physical accelerator at a time. At `torch.distributed` collectives, the active rank yields the device, waits for every rank, computes the cross-rank result, and resumes ranks in order. No external process-group initialization or subprocess launch is needed.

Lightning inserts a `DistributedSampler` using the virtual rank and replica count. During model setup, rank 0 broadcasts parameters and buffers. Training buffers are broadcast before each step when `broadcast_buffers` is enabled, gradients are averaged after backward, and no-sync accumulation regions skip synchronization. CPU and CUDA RNG state remains independent per rank and is restored after execution.

Common distributed operations are supported: `init_process_group`, `destroy_process_group`, `is_initialized`, rank/world-size queries, `barrier`, `broadcast`, `broadcast_object_list`, `all_reduce`, `reduce`, `all_gather`, `all_gather_into_tensor`, `all_gather_object`, and `reduce_scatter_tensor`. Rank divergence or different unused-parameter gradients raises an error.

This emulates DDP's model-visible communication semantics, not the native runtime. It does not exercise NCCL, network transport, subprocess isolation, communication overlap, `DistributedDataParallel` C++ reducers, custom DDP communication hooks, point-to-point operations, or backend-specific kernels. Access collectives through `torch.distributed`; aliases imported before the Trainer runs retain the original function. FSDP and DeepSpeed execution are not emulated.

## Source

- [ModelTester source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/testing/lightning_tester.py)
- [EmulatedDDPStrategy source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/testing/emulated_ddp_strategy.py)
