from collections.abc import Mapping
from typing import Any

from lightning import Trainer
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset

from lit_wsl.distillation import (
    CallableDistillationLoss,
    ChannelProjectionAdapter,
    CompositeDistillationLoss,
    DistillationBatch,
    DistillationLightningModule,
    FeatureMSELoss,
    FeatureRef,
    ModelInvocation,
    StandardDistillationAlgorithm,
    TemperatureKDLoss,
    WeightedDistillationLoss,
)
from lit_wsl.models import BaseLightningModule
from lit_wsl.training.params import LightningModuleBackpropParams


class TupleBatchAdapter:
    def __call__(self, batch: tuple[torch.Tensor, torch.Tensor]) -> DistillationBatch:
        features, targets = batch
        return DistillationBatch(
            teacher=ModelInvocation((features,), {}),
            student=ModelInvocation((features,), {}),
            target=targets,
        )


class TinyTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(5, 8)
        self.classifier = nn.Linear(8, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.relu(self.encoder(value)))


class TinyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(5, 4)
        self.classifier = nn.Linear(4, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.relu(self.encoder(value)))


class TimeseriesTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 8)
        self.classifier = nn.Linear(8, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.relu(self.encoder(value)).mean(dim=1))


class TimeseriesStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Conv1d(4, 3, kernel_size=1)
        self.classifier = nn.Linear(3, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.encoder(value))
        return self.classifier(features.mean(dim=-1))


class TimeseriesBatchAdapter:
    def __call__(self, batch: tuple[torch.Tensor, torch.Tensor]) -> DistillationBatch:
        value, target = batch
        return DistillationBatch(
            teacher=ModelInvocation((value,), {}),
            student=ModelInvocation((value.movedim(-1, 1),), {}),
            target=target,
            metadata={"valid_steps": torch.ones(value.shape[:2], device=value.device, dtype=torch.bool)},
        )


def _task_loss(context: Any) -> torch.Tensor:
    return functional.cross_entropy(context.student_output, context.batch.target)


def _build_module() -> DistillationLightningModule[tuple[torch.Tensor, torch.Tensor]]:
    criterion = CompositeDistillationLoss(
        [
            WeightedDistillationLoss("task", CallableDistillationLoss(_task_loss), weight=0.2),
            WeightedDistillationLoss("logits", TemperatureKDLoss(), weight=0.8),
        ]
    )
    algorithm = StandardDistillationAlgorithm(criterion)
    return DistillationLightningModule(
        teacher=TinyTeacher(),
        student=TinyStudent(),
        batch_adapter=TupleBatchAdapter(),
        algorithm=algorithm,
        optimizer_factory=lambda parameters: torch.optim.SGD(parameters, lr=0.01),
    )


def test_lightning_trainer_updates_student_only() -> None:
    torch.manual_seed(7)
    model = _build_module()
    teacher_before: Mapping[str, torch.Tensor] = {
        name: value.detach().clone() for name, value in model.teacher.state_dict().items()
    }
    student_before: Mapping[str, torch.Tensor] = {
        name: value.detach().clone() for name, value in model.student.state_dict().items()
    }
    features = torch.randn(8, 5)
    targets = torch.randint(0, 3, (8,))
    dataloader = DataLoader(TensorDataset(features, targets), batch_size=4)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        fast_dev_run=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )

    trainer.fit(model, train_dataloaders=dataloader, val_dataloaders=dataloader)
    assert any(name.startswith("distillation/total") for name in trainer.callback_metrics)

    predictions = trainer.predict(model, dataloaders=dataloader)

    assert predictions is not None
    assert all(torch.equal(teacher_before[name], value) for name, value in model.teacher.state_dict().items())
    assert any(not torch.equal(student_before[name], value) for name, value in model.student.state_dict().items())
    assert all(not parameter.requires_grad for parameter in model.teacher.parameters())
    assert not model.teacher.training


def test_optimizer_contains_no_teacher_parameters() -> None:
    model = _build_module()

    optimizers, schedulers = model.configure_optimizers()

    assert isinstance(model, BaseLightningModule)
    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Optimizer)
    assert schedulers == []
    teacher_parameter_ids = {id(parameter) for parameter in model.teacher.parameters()}
    assert all(id(parameter) not in teacher_parameter_ids for parameter in model.get_parameters())


def test_backprop_params_use_shared_base_configuration() -> None:
    criterion = CompositeDistillationLoss([WeightedDistillationLoss("logits", TemperatureKDLoss())])
    model = DistillationLightningModule(
        teacher=TinyTeacher(),
        student=TinyStudent(),
        batch_adapter=TupleBatchAdapter(),
        algorithm=StandardDistillationAlgorithm(criterion),
        backprop_params=LightningModuleBackpropParams(
            learning_rate=0.02,
            optimizer=torch.optim.AdamW,
            optimizer_params={"weight_decay": 0.1},
            lr_scheduler=torch.optim.lr_scheduler.StepLR,
            lr_scheduler_params=lambda optimizer: {"step_size": 1},
        ),
    )

    optimizers, schedulers = model.configure_optimizers()

    assert isinstance(optimizers[0], torch.optim.AdamW)
    assert optimizers[0].param_groups[0]["lr"] == 0.02
    assert isinstance(schedulers[0], torch.optim.lr_scheduler.StepLR)
    assert all(
        id(parameter) not in {id(teacher_parameter) for teacher_parameter in model.teacher.parameters()}
        for parameter in optimizers[0].param_groups[0]["params"]
    )


def test_lightning_trainer_supports_different_timeseries_layouts() -> None:
    criterion = CompositeDistillationLoss(
        [
            WeightedDistillationLoss("task", CallableDistillationLoss(_task_loss)),
            WeightedDistillationLoss(
                "features",
                FeatureMSELoss(
                    "representation",
                    "representation",
                    student_adapter=ChannelProjectionAdapter(8, channel_dim=-1),
                ),
            ),
        ]
    )
    algorithm = StandardDistillationAlgorithm(
        criterion,
        teacher_features=[FeatureRef("representation", "encoder")],
        student_features=[FeatureRef("representation", "encoder", extractor=lambda value: value.movedim(1, -1))],
    )
    model = DistillationLightningModule(
        teacher=TimeseriesTeacher(),
        student=TimeseriesStudent(),
        batch_adapter=TimeseriesBatchAdapter(),
        algorithm=algorithm,
        optimizer_factory=lambda parameters: torch.optim.AdamW(parameters, lr=0.01),
    )
    series = torch.randn(6, 10, 4)
    targets = torch.randint(0, 3, (6,))
    dataloader = DataLoader(TensorDataset(series, targets), batch_size=3)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        fast_dev_run=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )

    trainer.fit(model, train_dataloaders=dataloader)

    feature_loss = algorithm.criterion.terms[1].loss
    assert isinstance(feature_loss, FeatureMSELoss)
    assert isinstance(feature_loss.student_adapter, ChannelProjectionAdapter)
    assert all(not parameter.requires_grad for parameter in model.teacher.parameters())
