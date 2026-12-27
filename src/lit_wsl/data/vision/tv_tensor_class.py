from typing import Any

from torchvision import tv_tensors as tvt

from lit_wsl.data.tensor_class import TensorClass


class TVTensorClass(TensorClass):
    """TensorClass base that retains torchvision TVTensor fields."""

    def __getattribute__(self, name: str) -> Any:
        with tvt.set_return_type("TVTensor"):
            return super().__getattribute__(name)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        with tvt.set_return_type("TVTensor"):
            return super().get(*args, **kwargs)
