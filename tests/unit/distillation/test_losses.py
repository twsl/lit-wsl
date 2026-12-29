import pytest
import torch

from lit_wsl.distillation.adapters import ChannelProjectionAdapter, MeanFeatureAdapter
from lit_wsl.distillation.distillation_batch import DistillationBatch
from lit_wsl.distillation.distillation_context import DistillationContext
from lit_wsl.distillation.losses import FeatureMSELoss, TemperatureKDLoss
from lit_wsl.distillation.model_invocation import ModelInvocation


def _context(
    *,
    teacher_output: object = None,
    student_output: object = None,
    teacher_features: dict[str, object] | None = None,
    student_features: dict[str, object] | None = None,
) -> DistillationContext:
    invocation = ModelInvocation()
    return DistillationContext(
        raw_batch=None,
        batch=DistillationBatch(invocation, invocation),
        teacher_output=teacher_output,
        student_output=student_output,
        teacher_features=teacher_features or {},
        student_features=student_features or {},
        stage="train",
        batch_idx=0,
        epoch=0,
        global_step=0,
        device=torch.device("cpu"),
    )


def test_temperature_kd_is_zero_for_identical_predictions() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    context = _context(teacher_output=logits.detach(), student_output=logits)

    loss = TemperatureKDLoss(temperature=2.0)(context)

    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert logits.grad is not None


def test_temperature_kd_does_not_require_teacher_gradients() -> None:
    teacher = torch.tensor([[2.0, 0.0]], requires_grad=True)
    student = torch.tensor([[0.0, 2.0]], requires_grad=True)

    TemperatureKDLoss()(_context(teacher_output=teacher, student_output=student)).backward()

    assert teacher.grad is None
    assert student.grad is not None


def test_channel_projection_preserves_vision_and_timeseries_layouts() -> None:
    vision_adapter = ChannelProjectionAdapter(7, channel_dim=1)
    timeseries_adapter = ChannelProjectionAdapter(7, channel_dim=-1)

    vision = vision_adapter(torch.randn(2, 3, 4, 5))
    timeseries = timeseries_adapter(torch.randn(2, 10, 3))

    assert vision.shape == (2, 7, 4, 5)
    assert timeseries.shape == (2, 10, 7)


def test_mean_adapter_supports_temporal_reduction() -> None:
    feature = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    pooled = MeanFeatureAdapter(1)(feature)

    assert pooled.shape == (2, 4)


def test_feature_mse_projects_student_channel_axis() -> None:
    teacher = torch.randn(2, 6, 4, 4)
    student = torch.randn(2, 3, 4, 4, requires_grad=True)
    context = _context(
        teacher_features={"teacher_stage": teacher},
        student_features={"student_stage": student},
    )
    loss_fn = FeatureMSELoss(
        "teacher_stage",
        "student_stage",
        student_adapter=ChannelProjectionAdapter(6, channel_dim=1),
    )

    loss = loss_fn(context)
    loss.backward()

    assert loss.ndim == 0
    assert student.grad is not None
    assert teacher.grad is None
