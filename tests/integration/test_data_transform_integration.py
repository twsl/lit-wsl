from collections.abc import Callable
from typing import Any

from lightning import Trainer
from lightning.pytorch.trainer.states import RunningStage
import torch
from torch import nn

from lit_wsl.data.dummy import DummyDataModule, DummyDataset
from lit_wsl.models import BaseLightningModule
from lit_wsl.training.augmentation import StageAugmentations
from lit_wsl.training.stages import Stage
from lit_wsl.utils.batch import move_batch_to_device


class _RecordingTransform(nn.Module):
    def __init__(self, events: list[str], name: str, preferred_device: str) -> None:
        super().__init__()
        self.events = events
        self.name = name
        self.preferred = torch.device(preferred_device)

    @property
    def preferred_device(self) -> torch.device:
        return self.preferred

    def forward(self, batch: Any) -> Any:
        self.events.append(self.name)
        return batch


class _TransformingModel(BaseLightningModule[None, None, None]):
    def __init__(
        self,
        transforms: StageAugmentations[Any],
        batch_transfer_fn: Callable[[Any, torch.device, int], Any],
    ) -> None:
        super().__init__(
            model=nn.Linear(4, 1),
            loss_fn=nn.MSELoss(),
            weight_init_type=None,
            transforms=transforms,
            batch_transfer_fn=batch_transfer_fn,
        )
        self.training_steps = 0

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        features, targets = batch
        self.training_steps += 1
        return self.loss_fn(self.model(features), targets)


def test_trainer_applies_stage_transforms_around_custom_transfer() -> None:
    events: list[str] = []
    transforms = StageAugmentations[Any](
        train=[
            _RecordingTransform(events, "before", "cpu"),
            _RecordingTransform(events, "after", "meta"),
        ],
        module=True,
    )

    def transfer(batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        events.append("transfer")
        return move_batch_to_device(batch, device, dataloader_idx)

    model = _TransformingModel(transforms, transfer)
    data_module = DummyDataModule(
        get_dataset=lambda stage: DummyDataset(stage, (4,), (1,), num_samples=4),
        batch_size=2,
        loader_backend="torch",
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )

    trainer.fit(model, train_dataloaders=data_module.train_dataloader())

    assert isinstance(model.transforms, StageAugmentations)
    assert RunningStage.TRAINING in model.transforms
    assert model.training_steps == 1
    assert events == ["before", "transfer", "after"]
    assert isinstance(data_module.train_dataset, DummyDataset)
    assert data_module.train_dataset.stage is Stage.Training
