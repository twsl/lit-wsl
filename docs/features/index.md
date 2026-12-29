# Features

lit-wsl provides reusable Lightning components for model structure, training workflows, data handling, weight migration, observability, and testing. Choose a page by the problem it solves.

## Foundations

| Feature | Use it when |
| --- | --- |
| [Base Lightning Module](base_lightning_module.md) | Models share optimizer, metric, callback, weight, and module wiring. |
| [Transforms and Augmentations](transforms_and_augmentations.md) | Transform order depends on CPU/GPU transfer or Lightning stage. |
| [Data Modules and Loaders](data_modules_and_loaders.md) | Training needs reusable stage datasets, stateful loading, or node-based loader composition. |
| [Tensor and Vision Types](tensor_and_vision_types.md) | Samples and batches need typed tensor fields, ragged annotations, or torchvision metadata. |
| [Pretrained Weights](pretrained_weights.md) | Models define URL- or Hugging Face-backed pretrained state and preprocessing metadata. |

## Training Workflows

| Feature | Use it when |
| --- | --- |
| [Pretraining](pretraining.md) | Temporary heads and alternate datamodules should pretrain targets before the main task. |
| [Distillation](distillation.md) | A student should learn from teacher outputs or intermediate features. |
| [Staged Fine-tuning](staged_finetuning.md) | Module trees should become trainable at controlled epoch boundaries. |
| [LoRA Fine-tuning](lora_finetuning.md) | Fine-tuning should update low-rank adapters instead of the full model. |
| [Quantization Aware Training](quantization_aware_training.md) | Supported linear layers need torchao quantization-aware preparation. |

## Observability and Testing

| Feature | Use it when |
| --- | --- |
| [Combined Profiler](combined_profiler.md) | Lightning execution needs operator profiling, line profiling, and structured reports. |
| [GPU Stats Monitor](gpu_stats_monitor.md) | Lightning logs should include NVIDIA memory, utilization, and temperature metrics. |
| [Model Tester](model_tester.md) | Lightning models need reusable initialization, compile, serialization, smoke, and emulated DDP tests. |

## Weights and Model Inspection

| Feature | Use it when |
| --- | --- |
| [Weight Mapper](weight_mapper.md) | A source checkpoint and target architecture use different parameter names or shapes. |
| [Weight Mapping CLI](weight_mapping_cli.md) | Mapping hierarchies and candidates should be inspected without writing application code. |
| [Weight Renamer](weight_renamer.md) | Checkpoint keys need explicit rename, prefix replacement, or removal. |
| [Intermediate Layer Getter](intermediate_layer_getter.md) | A PyTorch forward pass should expose selected intermediate module outputs. |

## Find the API

Each page links to the public import path and explains the workflow. Use the [API reference](../api/lit_wsl/README.md) for every exposed symbol and signature.
