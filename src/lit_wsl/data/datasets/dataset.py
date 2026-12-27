from abc import ABC, abstractmethod

from torch.utils.data import Dataset

from lit_wsl.training.stages import Stage


class BaseDataset[SampleType](Dataset[SampleType], ABC):
    def __init__(self, stage: Stage) -> None:
        super().__init__()
        self.stage = stage

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int) -> SampleType:
        raise NotImplementedError
