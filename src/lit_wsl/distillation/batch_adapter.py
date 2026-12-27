from typing import Protocol

from lit_wsl.distillation.distillation_batch import DistillationBatch


class BatchAdapter[BatchT](Protocol):
    """Convert a transferred user batch into teacher and student invocations."""

    def __call__(self, batch: BatchT) -> DistillationBatch:
        """Prepare one arbitrary user batch for distillation."""
        ...
