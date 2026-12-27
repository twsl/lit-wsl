from typing import Protocol, runtime_checkable


@runtime_checkable
class DataTransformFn[InputT, OutputT](Protocol):
    def __call__(self, data: InputT) -> OutputT:
        """Apply transformation to data."""
