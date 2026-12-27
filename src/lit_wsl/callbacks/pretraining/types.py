"""Type contracts for generic pretraining sources and heads."""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor, nn

type BatchAdapter = Callable[[Any, torch.device], tuple[Any, Any]]
type RepresentationExtractor = Callable[[Any], Tensor]
type HeadFactory = Callable[[int, torch.device], nn.Module]
type LossFunction = Callable[[Tensor, Any], Tensor]
type MetricFunction = Callable[[Tensor, Any], Tensor | Mapping[str, Tensor]]
