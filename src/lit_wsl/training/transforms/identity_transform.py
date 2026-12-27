from lit_wsl.training.transforms.data_transform_module import DataTransformModule


class IdentityTransform[DataT](DataTransformModule[DataT, DataT]):
    """Return input data without copying or rebuilding it."""

    def forward(self, data: DataT) -> DataT:
        return data
