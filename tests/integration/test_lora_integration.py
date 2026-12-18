from lightning import LightningModule, Trainer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lit_wsl.callbacks.finetuning import LoRAFinetuning, LoRASettings
from lit_wsl.modules.lora import LoRA


class LoRALinearModule(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, targets = batch
        return nn.functional.mse_loss(self(features), targets)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_lora_callback_runs_one_cpu_training_step() -> None:
    features = torch.randn(8, 8)
    targets = torch.randn(8, 4)
    dataloader = DataLoader(TensorDataset(features, targets), batch_size=4)
    model = LoRALinearModule()
    callback = LoRAFinetuning(
        LoRASettings(
            rank=4,
            alpha=8.0,
            target_modules=[r".*"],
            target_module_types=["Linear"],
        )
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        fast_dev_run=1,
        logger=False,
        enable_checkpointing=False,
        callbacks=[callback],
    )

    trainer.fit(model, dataloader)

    assert isinstance(model.model, LoRA)
    assert callback._lora_applied is True
    assert all(param.requires_grad is False for param in model.model.module.parameters())
    assert all(param.requires_grad for param in model.model.lora_module.parameters())
