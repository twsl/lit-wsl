import os
from typing import ClassVar

from lightning import LightningModule, Trainer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from lit_wsl.testing.emulated_ddp_strategy import EmulatedDDPStrategy


class EmulatedDistributedModel(LightningModule):
    observations: ClassVar[list[tuple[int, tuple[str | None, ...], int]]] = []
    weights_by_rank: ClassVar[dict[int, torch.Tensor]] = {}

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 1)
        self.observed_topology: tuple[int, int, int, int] | None = None
        self.observed_environment: tuple[str | None, ...] | None = None
        self.observed_collective: int | None = None

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, targets = batch
        prediction = self.layer(features)
        self.observed_topology = (
            self.trainer.global_rank,
            self.trainer.local_rank,
            self.trainer.node_rank,
            self.trainer.world_size,
        )
        self.observed_environment = tuple(os.environ.get(key) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
        if torch.distributed.is_initialized():
            collective = torch.tensor(self.global_rank, device=self.device)
            torch.distributed.all_reduce(collective)
            self.observed_collective = int(collective)
            self.observations.append((self.global_rank, self.observed_environment, self.observed_collective))
        return torch.nn.functional.mse_loss(prediction, targets)

    def on_fit_end(self) -> None:
        self.weights_by_rank[self.global_rank] = self.layer.weight.detach().clone().cpu()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_trainer_executes_all_virtual_ddp_ranks_internally() -> None:
    EmulatedDistributedModel.observations = []
    EmulatedDistributedModel.weights_by_rank = {}
    dataset = TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
    dataloader = DataLoader(dataset, batch_size=2)
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)
    model = EmulatedDistributedModel()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        strategy=strategy,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    trainer.fit(model, train_dataloaders=dataloader)

    assert {rank for rank, _, _ in EmulatedDistributedModel.observations} == set(range(4))
    assert {value for _, _, value in EmulatedDistributedModel.observations} == {6}
    assert all(
        environment == (str(rank), str(rank), "4") for rank, environment, _ in EmulatedDistributedModel.observations
    )
    assert trainer.global_rank == 0
    assert trainer.world_size == 4
    assert strategy.model is model
    assert not torch.distributed.is_initialized()
    assert len(EmulatedDistributedModel.weights_by_rank) == 4


class RankConditionalModel(LightningModule):
    weights_by_rank: ClassVar[dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(4, 1, bias=False)
        self.rank_only = nn.Parameter(torch.tensor([1.0]))

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, targets = batch
        prediction = self.shared(features)
        if self.global_rank == 0:
            prediction = prediction + self.rank_only
        return torch.nn.functional.mse_loss(prediction, targets)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)

    def on_fit_end(self) -> None:
        self.weights_by_rank[self.global_rank] = (
            self.shared.weight.detach().clone().cpu(),
            self.rank_only.detach().clone().cpu(),
        )


def test_trainer_replays_collectives_and_syncs_gradients() -> None:
    EmulatedDistributedModel.observations = []
    EmulatedDistributedModel.weights_by_rank = {}
    dataset = TensorDataset(torch.arange(24, dtype=torch.float32).reshape(6, 4), torch.arange(6.0).reshape(6, 1))
    dataloader = DataLoader(dataset, batch_size=1)
    model = EmulatedDistributedModel()
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        strategy=EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 2),
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    trainer.fit(model, train_dataloaders=dataloader)

    assert EmulatedDistributedModel.observations == [(0, ("0", "0", "2"), 1), (1, ("1", "1", "2"), 1)]
    weights = list(EmulatedDistributedModel.weights_by_rank.values())
    assert len(weights) == 2
    assert torch.equal(weights[0], weights[1])
    assert torch.equal(model.layer.weight.detach().cpu(), weights[0])
    assert not torch.distributed.is_initialized()


def test_trainer_supports_find_unused_parameters() -> None:
    RankConditionalModel.weights_by_rank = {}
    dataset = TensorDataset(torch.randn(8, 4), torch.randn(8, 1))
    strategy = EmulatedDDPStrategy(
        parallel_devices=[torch.device("cpu")] * 2,
        find_unused_parameters=True,
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        strategy=strategy,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )

    trainer.fit(RankConditionalModel(), train_dataloaders=DataLoader(dataset, batch_size=1))

    shared, rank_only = RankConditionalModel.weights_by_rank[0]
    for other_shared, other_rank_only in RankConditionalModel.weights_by_rank.values():
        assert torch.equal(shared, other_shared)
        assert torch.equal(rank_only, other_rank_only)
