import torch
from torch import Tensor

from lit_wsl.data.datasets.dataset import BaseDataset
from lit_wsl.training.stages import Stage


class DummyDataset(BaseDataset[tuple[Tensor, ...]]):
    def __init__(self, stage: Stage, *shapes: tuple[int, ...], num_samples: int = 1000) -> None:
        """Initialize a new dummy dataset.

        Args:
            stage: The stage for which the dataset is being created.
            shapes: The shapes of the tensors to generate for each sample.
            num_samples: The number of samples to generate.

        Example:
            >>> from torch.utils.data import DataLoader
            >>> ds = DummyDataset(Stage.Training, (1, 28, 28), (1,))
            >>> dl = DataLoader(ds, batch_size=7)
            >>> # get first batch
            >>> batch = next(iter(dl))
            >>> x, y = batch
            >>> x.size()
            torch.Size([7, 1, 28, 28])
            >>> y.size()
            torch.Size([7, 1])

        Raises:
            ValueError: If `num_samples` is less than 1.
        """
        super().__init__(stage)
        self.stage = stage
        self.shapes = shapes

        if num_samples < 1:
            raise ValueError("Provide an argument greater than 0 for `num_samples`")

        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        sample = [torch.rand(shape) for shape in self.shapes]
        return tuple(sample)
