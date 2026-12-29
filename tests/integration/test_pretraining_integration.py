from typing import Any

from lightning import LightningDataModule, LightningModule, Trainer
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lit_wsl.callbacks.pretraining import PretrainingCallback, PretrainingHead, PretrainingSource


class _TrackingDataModule(LightningDataModule):
    def __init__(self) -> None:
        super().__init__()
        self.setup_stages: list[str] = []

    def setup(self, stage: str) -> None:
        self.setup_stages.append(stage)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            TensorDataset(torch.randn(4, 4), torch.randint(0, 2, (4,))),
            batch_size=2,
        )


class _PretrainingNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(4, 3)
        self.head = nn.Linear(3, 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(features))


class _PretrainingModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = _PretrainingNetwork()
        self.normal_training_steps = 0

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.model(features)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        features, targets = batch
        self.normal_training_steps += 1
        return nn.functional.cross_entropy(self(features), targets)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_pretraining_callback_switches_back_to_normal_training() -> None:
    original_data = _TrackingDataModule()
    pretraining_data = _TrackingDataModule()
    pretraining_loss_calls: list[int] = []

    def batch_adapter(batch: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        features, targets = batch
        return features.to(device), targets.to(device)

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pretraining_loss_calls.append(int(logits.shape[0]))
        return nn.functional.cross_entropy(logits, targets)

    source = PretrainingSource(
        name="classification",
        datamodule=pretraining_data,
        batch_adapter=batch_adapter,
        loss_fn=loss_fn,
        epochs=1,
        heads=(
            PretrainingHead(
                name="classifier",
                target_module="backbone",
                replacement_target="head",
                head_factory=lambda in_features, device: nn.Linear(in_features, 2).to(device),
            ),
        ),
    )
    callback = PretrainingCallback([source])
    model = _PretrainingModel()
    original_head = model.model.head
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=[callback],
    )

    trainer.fit(model, datamodule=original_data)

    assert pretraining_loss_calls
    assert pretraining_data.setup_stages == ["fit"]
    assert model.normal_training_steps == 1
    assert model.model.head is original_head
    assert callback.in_pretraining is False
    assert model.automatic_optimization is True
    assert all(parameter.requires_grad for parameter in model.model.parameters())


def test_pretraining_callback_rejects_explicit_dataloaders() -> None:
    pretraining_data = _TrackingDataModule()
    source = PretrainingSource(
        name="classification",
        datamodule=pretraining_data,
        batch_adapter=lambda batch, device: (batch[0].to(device), batch[1].to(device)),
        loss_fn=nn.functional.cross_entropy,
        epochs=1,
        heads=(
            PretrainingHead(
                name="classifier",
                target_module="backbone",
                replacement_target="head",
                head_factory=lambda in_features, device: nn.Linear(in_features, 2).to(device),
            ),
        ),
    )
    callback = PretrainingCallback([source])
    model = _PretrainingModel()
    dataloader = DataLoader(
        TensorDataset(torch.randn(4, 4), torch.randint(0, 2, (4,))),
        batch_size=2,
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=[callback],
    )

    with pytest.raises(TypeError, match="requires a LightningDataModule"):
        trainer.fit(model, train_dataloaders=dataloader)

    assert pretraining_data.setup_stages == []
    assert model.automatic_optimization is True
