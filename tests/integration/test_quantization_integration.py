from typing import cast

from lightning import LightningModule, Trainer
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("torchao", reason="torchao is required for quantization integration tests")
from torchao.quantization import Int8DynamicActivationIntxWeightConfig

from lit_wsl.callbacks.quantization import QuantizationAwareTrainingCallback, QuantizationSettings


class _QuantizedTrainingModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8))
        self.training_steps = 0

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        features, targets = batch
        self.training_steps += 1
        return nn.functional.mse_loss(self.model(features), targets)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_qat_callback_prepares_trains_and_converts_with_real_torchao() -> None:
    callback = QuantizationAwareTrainingCallback(
        QuantizationSettings(
            quant_type=Int8DynamicActivationIntxWeightConfig(),
            convert_on_fit_end=True,
        )
    )
    model = _QuantizedTrainingModel()
    dataloader = DataLoader(
        TensorDataset(torch.randn(8, 64), torch.randn(8, 8)),
        batch_size=4,
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=[callback],
    )

    trainer.fit(model, train_dataloaders=dataloader)

    assert model.training_steps == 1
    assert callback._prepared is False
    output = cast(torch.Tensor, model.model(torch.randn(2, 64)))
    assert output.shape == (2, 8)
    assert torch.isfinite(output).all()
