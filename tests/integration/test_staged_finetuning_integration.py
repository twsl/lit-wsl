from typing import cast

from lightning import LightningModule, Trainer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lit_wsl.callbacks.finetuning import ModuleFinetuningSchedule, StagedModuleFinetuning


class StagedHeadsModule(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.ModuleDict(
            {
                "neck": nn.Linear(4, 4),
                "detection_head": nn.Linear(4, 2),
                "classification_head": nn.Linear(4, 3),
                "base_head": nn.Linear(4, 1),
            }
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.model["neck"](features)
        return (
            self.model["detection_head"](latent),
            self.model["classification_head"](latent),
            self.model["base_head"](latent),
        )

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        features, *targets = batch
        predictions = self(features)
        return torch.stack(
            [
                nn.functional.mse_loss(prediction, target)
                for prediction, target in zip(predictions, targets, strict=True)
            ]
        ).sum()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(filter(lambda parameter: parameter.requires_grad, self.parameters()), lr=0.1)


def test_trainer_hands_shared_stage_to_one_head() -> None:
    features = torch.randn(4, 4)
    targets = (torch.randn(4, 2), torch.randn(4, 3), torch.randn(4, 1))
    dataloader = DataLoader(TensorDataset(features, *targets), batch_size=2)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule(
                "shared-stage",
                [r"^neck$", r"^detection_head$", r"^classification_head$"],
                start_at_epoch=0,
                initial_lr=0.01,
            ),
            ModuleFinetuningSchedule(
                "continued-head",
                [r"^detection_head$"],
                start_at_epoch=1,
                initial_lr=0.001,
            ),
        ]
    )
    model = StagedHeadsModule()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=[callback],
    )

    trainer.fit(model, dataloader)

    assert not model.model["neck"].weight.requires_grad
    assert model.model["detection_head"].weight.requires_grad
    assert not model.model["classification_head"].weight.requires_grad
    assert callback._state["continued-head:detection_head"]["active"] is True
    parameter_ids = [id(parameter) for group in trainer.optimizers[0].param_groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))


def test_trainer_supports_warmup_before_staged_activation() -> None:
    features = torch.randn(4, 4)
    targets = (torch.randn(4, 2), torch.randn(4, 3), torch.randn(4, 1))
    dataloader = DataLoader(TensorDataset(features, *targets), batch_size=2)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule(
                "warmup-stage",
                [r"^neck$", r"^detection_head$", r"^classification_head$"],
                start_at_epoch=1,
                initial_lr=0.01,
            )
        ],
        start_at_epoch=1,
    )
    model = StagedHeadsModule()
    neck = cast(nn.Linear, model.model["neck"])
    detection_head = cast(nn.Linear, model.model["detection_head"])
    classification_head = cast(nn.Linear, model.model["classification_head"])
    initial_neck_weight = neck.weight.detach().clone()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=[callback],
    )

    trainer.fit(model, dataloader)

    assert not torch.equal(neck.weight, initial_neck_weight)
    assert neck.weight.requires_grad
    assert detection_head.weight.requires_grad
    assert classification_head.weight.requires_grad
    assert not model.model["base_head"].weight.requires_grad
    assert callback._strategy_started is True
