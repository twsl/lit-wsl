import torch
from torch import nn
from torch.nn import functional

from lit_wsl.distillation.adapters import ChannelProjectionAdapter
from lit_wsl.distillation.algorithms import StandardDistillationAlgorithm
from lit_wsl.distillation.distillation_batch import DistillationBatch
from lit_wsl.distillation.features import FeatureRef
from lit_wsl.distillation.losses.callable_distillation_loss import CallableDistillationLoss
from lit_wsl.distillation.losses.composite_distillation_loss import CompositeDistillationLoss
from lit_wsl.distillation.losses.feature_mse_loss import FeatureMSELoss
from lit_wsl.distillation.losses.linear_warmup_schedule import LinearWarmupSchedule
from lit_wsl.distillation.losses.temperature_kd_loss import TemperatureKDLoss
from lit_wsl.distillation.losses.weighted_distillation_loss import WeightedDistillationLoss
from lit_wsl.distillation.model_invocation import ModelInvocation
from lit_wsl.distillation.policies import FrozenTeacherPolicy


class Teacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(5, 6)
        self.head = nn.Linear(6, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.encoder(value)))


class Student(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(5, 4)
        self.classifier = nn.Linear(4, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.relu(self.projection(value)))


def test_standard_algorithm_composes_task_kd_and_feature_losses() -> None:
    teacher = Teacher()
    student = Student()
    policy = FrozenTeacherPolicy()
    policy.prepare(teacher)
    criterion = CompositeDistillationLoss(
        [
            WeightedDistillationLoss(
                "task",
                CallableDistillationLoss(
                    lambda context: functional.cross_entropy(context.student_output, context.batch.target)
                ),
                weight=0.2,
            ),
            WeightedDistillationLoss("logits", TemperatureKDLoss(), weight=0.8),
            WeightedDistillationLoss(
                "features",
                FeatureMSELoss(
                    "embedding",
                    "embedding",
                    student_adapter=ChannelProjectionAdapter(6, channel_dim=-1),
                ),
                weight=0.5,
                schedule=LinearWarmupSchedule(10, unit="step"),
            ),
        ]
    )
    algorithm = StandardDistillationAlgorithm(
        criterion,
        teacher_features=[FeatureRef("embedding", "encoder")],
        student_features=[FeatureRef("embedding", "projection")],
    )
    features = torch.randn(4, 5)
    targets = torch.tensor([0, 1, 2, 1])
    batch = DistillationBatch(
        teacher=ModelInvocation((features,), {}),
        student=ModelInvocation((features,), {}),
        target=targets,
    )

    result = algorithm(
        teacher,
        student,
        (features, targets),
        batch,
        policy,
        batch_idx=0,
        epoch=0,
        global_step=5,
        device=torch.device("cpu"),
    )
    result.total.backward()

    assert set(result.raw_losses) == {"task", "logits", "features"}
    assert torch.equal(result.weighted_losses["features"], result.raw_losses["features"] * 0.25)
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert all(parameter.grad is not None for parameter in student.parameters())
    assert not teacher.training
