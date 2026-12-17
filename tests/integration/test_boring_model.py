from typing import Any

from lightning import LightningModule
from lightning.pytorch.utilities.types import STEP_OUTPUT
import pytest
import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.sgd import SGD

from lit_wsl.testing.lightning_tester import ModelTester, ModelTesterMixin


class BoringModel(LightningModule):
    def __init__(self, in_features: int = 32, out_features: int = 2) -> None:
        super().__init__()
        self.layer = nn.Linear(in_features, out_features)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer(x)

    def loss(self, batch: Tensor, prediction: Tensor) -> Tensor:
        # Arbitrary supervised loss to update model weights during fit calls
        return nn.functional.mse_loss(prediction, batch)

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> dict:
        feat, targets = batch
        output = self.forward(feat)
        loss = self.loss(targets, output)
        return {"loss": loss}

    def on_train_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int) -> None:
        return super().on_train_batch_end(outputs, batch, batch_idx)

    def training_step_end(self, training_step_outputs: dict) -> dict:
        return training_step_outputs

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> dict:
        feat, targets = batch
        output = self.forward(feat)
        loss = self.loss(targets, output)
        return {"x": loss}

    def on_validation_batch_end(
        self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        return super().on_validation_batch_end(outputs, batch, batch_idx, dataloader_idx)

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> dict:
        feat, targets = batch
        output = self.forward(feat)
        loss = self.loss(targets, output)
        self.log("fake_test_acc", loss)
        return {"y": loss}

    def on_test_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        return super().on_test_batch_end(outputs, batch, batch_idx, dataloader_idx)

    def predict_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        feat, targets = batch
        output = self.forward(feat)
        return output

    def on_predict_batch_end(self, outputs: Any | None, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        return super().on_predict_batch_end(outputs, batch, batch_idx, dataloader_idx)

    def configure_optimizers(self) -> tuple[list[SGD], list[CosineAnnealingLR]]:
        optimizer = SGD(self.layer.parameters(), lr=0.1)
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=1024)
        return [optimizer], [lr_scheduler]


class TestBoringModel(ModelTesterMixin[BoringModel, torch.Tensor]):
    @pytest.fixture()
    def model_tester(self) -> ModelTester[BoringModel, torch.Tensor]:
        return ModelTester(
            BoringModel,
            input_shape=(1, 32),
            output_shape=(1, 2),
        )
