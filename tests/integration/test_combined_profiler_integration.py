from lightning import LightningModule, Trainer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lit_wsl.training.profilers import CombinedProfiler


class TinyCombinedProfilerModel(LightningModule):
    def __init__(self, profiler: CombinedProfiler) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 1)
        self.profiler = profiler

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        value, target = batch
        with self.profiler.profile("custom_processing"):
            prediction = self.layer(value).squeeze(-1)
        return nn.functional.mse_loss(prediction, target)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_combined_profiler_runs_in_cpu_trainer() -> None:
    profiler = CombinedProfiler(
        functions_to_profile=[TinyCombinedProfilerModel.training_step],
        export_to_chrome=False,
        print_summary=False,
        print_line_stats=False,
        log_metrics=False,
    )
    model = TinyCombinedProfilerModel(profiler)
    features = torch.randn(8, 4)
    targets = torch.randn(8)
    dataloader = DataLoader(TensorDataset(features, targets), batch_size=4)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        fast_dev_run=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        profiler=profiler,
    )

    trainer.fit(model, train_dataloaders=dataloader)

    assert any("custom_processing" in action for action in profiler._recorded_durations)
    assert profiler.get_expensive_lines(1)
