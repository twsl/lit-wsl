from lightning import LightningModule, Trainer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lit_wsl.training import MuSGD


class _MuSGDModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 1)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        features, targets = batch
        return nn.functional.mse_loss(self.layer(features).squeeze(-1), targets)

    def configure_optimizers(self) -> MuSGD:
        return MuSGD(
            self.parameters(),
            lr=0.01,
            momentum=0.9,
            mu_lr=0.5,
            mu_momentum=0.95,
        )


def test_musgd_updates_parameters_through_lightning_trainer() -> None:
    model = _MuSGDModel()
    initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    dataloader = DataLoader(
        TensorDataset(torch.randn(8, 4), torch.randn(8)),
        batch_size=4,
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )

    trainer.fit(model, train_dataloaders=dataloader)

    optimizer = trainer.optimizers[0]
    assert isinstance(optimizer, MuSGD)
    assert any(
        not torch.equal(parameter, initial)
        for parameter, initial in zip(model.parameters(), initial_parameters, strict=True)
    )
    assert any(state.get("momentum_buffer") is not None for state in optimizer.state.values())
    assert any(state.get("mu_buffer") is not None for state in optimizer.state.values())
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
