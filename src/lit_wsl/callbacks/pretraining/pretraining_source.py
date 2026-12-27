"""Configuration for one custom pretraining source."""

from collections.abc import Sequence
from dataclasses import dataclass

from lightning import LightningDataModule

from lit_wsl.callbacks.pretraining.pretraining_head import PretrainingHead
from lit_wsl.callbacks.pretraining.types import BatchAdapter, LossFunction, MetricFunction


@dataclass(frozen=True)
class PretrainingSource:
    """Define a custom source and its pretraining objectives.

    Args:
        name: Unique name for this source.
        datamodule: Lightning data module supplying source batches.
        batch_adapter: Convert a source batch into model input and target.
        loss_fn: Compute scalar loss from logits and target.
        heads: Replacement heads trained with this source.
        epochs: Number of epochs to run this source.
        metric_fn: Optional function producing scalar or named metrics.

    Raises:
        TypeError: If configuration values have invalid types.
        ValueError: If configuration values are empty or out of range.
    """

    name: str
    datamodule: LightningDataModule
    batch_adapter: BatchAdapter
    loss_fn: LossFunction
    heads: Sequence[PretrainingHead]
    epochs: int = 10
    metric_fn: MetricFunction | None = None

    def __post_init__(self) -> None:
        """Validate source configuration.

        Raises:
            TypeError: If configuration values have invalid types.
            ValueError: If configuration values are empty or out of range.
        """
        if not self.name:
            raise ValueError("source name must be a non-empty string")
        if not isinstance(self.datamodule, LightningDataModule):
            raise TypeError("datamodule must be a LightningDataModule")
        if not callable(self.batch_adapter):
            raise TypeError("batch_adapter must be callable")
        if not callable(self.loss_fn):
            raise TypeError("loss_fn must be callable")
        if not self.heads:
            raise ValueError("heads must contain at least one PretrainingHead")
        if not all(isinstance(head, PretrainingHead) for head in self.heads):
            raise TypeError("heads entries must be PretrainingHead instances")
        if isinstance(self.epochs, bool) or self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if self.metric_fn is not None and not callable(self.metric_fn):
            raise TypeError("metric_fn must be callable")
