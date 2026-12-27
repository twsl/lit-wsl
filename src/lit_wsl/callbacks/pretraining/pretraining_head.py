"""Configuration for one temporary pretraining head."""

from dataclasses import dataclass

from lit_wsl.callbacks.pretraining.types import HeadFactory, RepresentationExtractor


@dataclass(frozen=True)
class PretrainingHead:
    """Describe a temporary head for a pretraining source.

    Args:
        name: Unique name for the head within one source.
        target_module: Model module path used to produce representations.
        replacement_target: Model module path replaced by the temporary head.
        head_factory: Build a head from representation width and device.
        representation_fn: Extract a tensor from the target module output.
        in_features: Known representation width. Infer from a batch when omitted.
        learning_rate: Learning rate for the temporary head optimizer.
        freeze_target: Whether target-module parameters stay frozen while pretraining.

    Raises:
        TypeError: If configuration values have invalid types.
        ValueError: If configuration values are empty or out of range.
    """

    name: str
    target_module: str
    replacement_target: str
    head_factory: HeadFactory
    representation_fn: RepresentationExtractor | None = None
    in_features: int | None = None
    learning_rate: float = 1e-4
    freeze_target: bool = True

    def __post_init__(self) -> None:
        """Validate head configuration.

        Raises:
            TypeError: If configuration values have invalid types.
            ValueError: If configuration values are empty or out of range.
        """
        if not self.name:
            raise ValueError("head name must be a non-empty string")
        if not self.replacement_target:
            raise ValueError("replacement_target must be a non-empty module path")
        if not callable(self.head_factory):
            raise TypeError("head_factory must be callable")
        if self.representation_fn is not None and not callable(self.representation_fn):
            raise TypeError("representation_fn must be callable")
        if self.in_features is not None and (isinstance(self.in_features, bool) or self.in_features <= 0):
            raise ValueError("in_features must be a positive integer")
        if isinstance(self.learning_rate, bool):
            raise TypeError("learning_rate must be numeric")
        if self.learning_rate < 0:
            raise ValueError("learning_rate must be non-negative")
