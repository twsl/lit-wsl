# lit-wsl

[![Build](https://github.com/twsl/lit-wsl/actions/workflows/build.yaml/badge.svg)](https://github.com/twsl/lit-wsl/actions/workflows/build.yaml)
[![Documentation](https://github.com/twsl/lit-wsl/actions/workflows/docs.yaml/badge.svg?branch=main&event=workflow_run)](https://github.com/twsl/lit-wsl/actions/workflows/docs.yaml)
<!--- [![PyPI - Package Version](https://img.shields.io/pypi/v/lit-wsl?logo=pypi&style=flat&color=orange)](https://pypi.org/project/lit-wsl/) -->
<!--- [![PyPI - Python Version](https://img.shields.io/pypi/pyversions/lit-wsl?logo=pypi&style=flat&color=blue)](https://pypi.org/project/lit-wsl/) -->
[![Docs with Zensical](https://img.shields.io/badge/Zensical-docs?style=flat&logo=zensical&logoColor=white&color=%23526CFE)](https://zensical.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![linting: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![prek](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json)](https://github.com/j178/prek)
[![security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![Semantic Versions](https://img.shields.io/badge/%20%20%F0%9F%93%A6%F0%9F%9A%80-semantic--versions-e10079.svg)](https://github.com/twsl/lit-wsl/releases)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-border.json)](https://github.com/copier-org/copier)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/twsl/lit-wsl/blob/main/LICENSE)

My personal library of reusable Pytorch Lightning components

## Features

- [FeatureCapture](./docs/features/feature_capture.md) ([src](./src/lit_wsl/utils/feature_capture.py))
- [WeightRenamer](./docs/features/weight_renamer.md) ([src](./src/lit_wsl/models/weight_renamer.py))
- [LoRAFinetuning](./docs/features/lora_finetuning.md) ([src](./src/lit_wsl/callbacks/finetuning/lora.py))
- [NvidiaGPUStatsMonitor](./docs/features/gpu_stats_monitor.md) ([src](./src/lit_wsl/callbacks/gpu_monitoring.py))
- [QuantizationAwareTrainingCallback](./docs/features/quantization_aware_training.md) ([src](./src/lit_wsl/callbacks/quantization.py))
- [WeightMapper](./docs/features/weight_mapper.md) ([src](./src/lit_wsl/mapper/weight_mapper.py))
- [ModelTester](./docs/features/model_tester.md) ([src](./src/lit_wsl/testing/lightning_tester.py))

## Installation

With `pip`:

```bash
python -m pip install lit-wsl
```

With [`uv`](https://docs.astral.sh/uv/):

```bash
uv add lit-wsl
```

## How to use it

```python
from lightning import Trainer
from lit_wsl.data.weights import WeightRenamer
from lit_wsl.mapper import WeightMapper
from lit_wsl import callbacks

# add callbacks
trainer = Trainer(callbacks=[
    callbacks.*,
    ...
])

```

## Docs

```bash
uv run zensical build --clean --strict
```

## Update template

```bash
copier update --trust -A --vcs-ref=HEAD
```

The generated SPEC 0 workflow updates dependency floors and GitHub Actions files.
Configure a repository secret named `PAT` with permission to update workflows so the automated pull request can be created.
The optional Copier auto-update workflow uses the same secret.

## Credits

This project was generated with [![🚀 python project template.](https://img.shields.io/badge/python--project--template-%F0%9F%9A%80-brightgreen)](https://github.com/twsl/python-project-template)
