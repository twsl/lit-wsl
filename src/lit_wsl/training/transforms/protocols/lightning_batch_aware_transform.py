from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class LightningBatchAwareTransform(Protocol):
    """Structural interface for Lightning batch-transfer-aware transforms."""

    def on_before_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply the pre-transfer transform phase."""

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply the post-transfer transform phase."""

    def transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        """Move a nested batch onto the target device."""
