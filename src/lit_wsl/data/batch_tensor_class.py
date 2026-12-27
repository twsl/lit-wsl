from collections.abc import Sequence
from typing import Literal

from tensordict import TensorClass, lazy_stack, maybe_dense_stack, stack

type BatchMode = Literal["dense", "auto", "lazy"]


class BatchTensorClass[SampleT: TensorClass]:
    """Collate and unbatch fixed-schema tensor data."""

    @classmethod
    def from_list(cls, samples: Sequence[SampleT], *, mode: BatchMode = "lazy", batch_dim: int = 0) -> SampleT:
        """Stack unbatched samples while preserving their concrete class."""
        if not samples:
            raise ValueError("Cannot create a batch from an empty sequence.")

        sample_type = type(samples[0])
        if any(type(sample) is not sample_type for sample in samples):
            raise TypeError(f"All samples must have the same type: {sample_type.__name__}.")

        if any(sample.batch_size != () for sample in samples):
            raise ValueError("All samples must be unbatched.")

        keys = tuple(samples[0].keys())
        if any(tuple(sample.keys()) != keys for sample in samples):
            raise TypeError("All samples must contain the same fields.")

        match mode:
            case "dense":
                return stack(list(samples), dim=batch_dim)
            case "auto":
                return maybe_dense_stack(list(samples), dim=batch_dim)
            case "lazy":
                return lazy_stack(list(samples), dim=batch_dim)
            case _:
                raise ValueError(f"Unknown batch mode: {mode}")

    @classmethod
    def to_list(cls, batch: SampleT, *, batch_dim: int = 0) -> list[SampleT]:
        """Return unbatched samples from a one-dimensional batch."""
        if len(batch.batch_size) != 1:
            raise ValueError("Batch must have exactly one batch dimension.")
        return list(batch.unbind(batch_dim))
