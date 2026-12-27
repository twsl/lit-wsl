import torch

from lit_wsl.training.transforms.data_transform_module import DataTransformModule
from lit_wsl.training.transforms.protocols.data_transform_fn import DataTransformFn


class TorchvisionTransform[InputT, OutputT](DataTransformModule[InputT, OutputT]):
    """Apply a torchvision v2 transform once to a complete nested input."""

    def __init__(
        self,
        transform: DataTransformFn[InputT, OutputT],
        preferred_device: torch.device | str | None = "cpu",
    ) -> None:
        super().__init__(preferred_device)
        self.transform = transform

    def forward(self, data: InputT) -> OutputT:
        return self.transform(data)
