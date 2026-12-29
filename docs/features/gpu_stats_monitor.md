# NvidiaGPUStatsMonitor

`NvidiaGPUStatsMonitor` collects NVIDIA GPU metrics with `nvidia-smi` and logs them through the configured Lightning logger.

## Basic usage

```python
from lightning import Trainer

from lit_wsl.callbacks import NvidiaGPUStatsMonitor

trainer = Trainer(
    accelerator="gpu",
    devices=1,
    callbacks=[
        NvidiaGPUStatsMonitor(
            memory_utilization=True,
            gpu_utilization=True,
            intra_step_time=False,
            inter_step_time=False,
            fan_speed=False,
            temperature=False,
        )
    ],
)
trainer.fit(model, datamodule=datamodule)
```

## Available metrics

- Memory used, free, and utilization
- GPU utilization
- Batch intra-step time
- Batch inter-step time
- Fan speed
- GPU and memory temperature

Metrics are collected at batch boundaries when the Lightning logger requests a log update.

## Prerequisites

The callback requires:

- NVIDIA driver with `nvidia-smi` available on `PATH`
- A Lightning logger
- Lightning CUDA accelerator availability
- At least one selected CUDA device

NVIDIA-visible device IDs are mapped to selected logical CUDA device IDs. Logged metric names include the logical device ID and metric unit.

## Source

[NvidiaGPUStatsMonitor source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/callbacks/gpu_monitoring.py)
