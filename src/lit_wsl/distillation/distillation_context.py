from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch

from lit_wsl.distillation.distillation_batch import DistillationBatch

DistillationStage = Literal["train", "validate", "test", "predict"]


@dataclass(frozen=True, slots=True)
class DistillationContext:
    """Inputs and outputs available to one distillation loss computation.

    Args:
        raw_batch: Batch before the distillation adapter runs.
        batch: Model invocations, target, and metadata for the current step.
        teacher_output: Adapted teacher output.
        student_output: Adapted student output.
        teacher_features: Captured teacher intermediates, keyed by alias.
        student_features: Captured student intermediates, keyed by alias.
        stage: Current Lightning stage.
        batch_idx: Current batch index.
        epoch: Current epoch.
        global_step: Number of completed optimizer steps.
        device: Device used for the current step.
    """

    raw_batch: Any
    batch: DistillationBatch
    teacher_output: Any
    student_output: Any
    teacher_features: Mapping[str, Any]
    student_features: Mapping[str, Any]
    stage: DistillationStage
    batch_idx: int
    epoch: int
    global_step: int
    device: torch.device
