from collections.abc import Callable, Iterable
from typing import Any, cast

from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lit_wsl.distillation.algorithms import DistillationAlgorithm
from lit_wsl.distillation.batch_adapter import BatchAdapter
from lit_wsl.distillation.distillation_batch import DistillationBatch
from lit_wsl.distillation.distillation_result import DistillationResult
from lit_wsl.distillation.policies import FrozenTeacherPolicy, TeacherPolicy
from lit_wsl.models.lightning import BaseLightningModule
from lit_wsl.training.params import LightningModuleBackpropParams

OptimizerFactory = Callable[[Iterable[nn.Parameter]], Optimizer]
SchedulerFactory = Callable[[Optimizer], LRScheduler]


class DistillationLightningModule[BatchT](BaseLightningModule[None, Any, Any]):
    """Train a student from a teacher through a replaceable distillation algorithm."""

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        batch_adapter: BatchAdapter[BatchT],
        algorithm: DistillationAlgorithm,
        optimizer_factory: OptimizerFactory | None = None,
        scheduler_factory: SchedulerFactory | None = None,
        teacher_policy: TeacherPolicy | None = None,
        backprop_params: LightningModuleBackpropParams | None = None,
    ) -> None:
        if not isinstance(teacher, nn.Module):
            raise TypeError("teacher must be a torch.nn.Module")
        if not isinstance(student, nn.Module):
            raise TypeError("student must be a torch.nn.Module")
        if not callable(batch_adapter):
            raise TypeError("batch_adapter must be callable")
        if not isinstance(algorithm, DistillationAlgorithm):
            raise TypeError("algorithm must be a DistillationAlgorithm")
        if optimizer_factory is not None and not callable(optimizer_factory):
            raise TypeError("optimizer_factory must be callable")
        if scheduler_factory is not None and not callable(scheduler_factory):
            raise TypeError("scheduler_factory must be callable")
        if backprop_params is not None and not isinstance(backprop_params, LightningModuleBackpropParams):
            raise TypeError("backprop_params must be a LightningModuleBackpropParams")
        if backprop_params is not None and optimizer_factory is not None:
            raise ValueError("provide either backprop_params or optimizer_factory, not both")
        if backprop_params is None and optimizer_factory is None:
            raise TypeError("provide backprop_params or optimizer_factory")
        if teacher_policy is not None and not isinstance(teacher_policy, TeacherPolicy):
            raise TypeError("teacher_policy must be a TeacherPolicy")

        def build_optimizer(params: Iterable[nn.Parameter], **kwargs: Any) -> Optimizer:
            del kwargs
            if optimizer_factory is None:
                raise RuntimeError("optimizer factory is unavailable")
            return optimizer_factory(params)

        def build_scheduler(optimizer: Optimizer, **kwargs: Any) -> LRScheduler:
            del kwargs
            if scheduler_factory is None:
                raise RuntimeError("scheduler factory is unavailable")
            return scheduler_factory(optimizer)

        if backprop_params is None:
            if optimizer_factory is None:
                raise TypeError("optimizer_factory is required without backprop_params")
            backprop_params = LightningModuleBackpropParams(
                learning_rate=None,
                optimizer=build_optimizer,
                optimizer_params={},
                lr_scheduler=build_scheduler if scheduler_factory is not None else None,
                lr_scheduler_params=None,
            )
        super().__init__(
            model=student,
            loss_fn=algorithm,
            backprop_params=backprop_params,
            weight_init_type=None,
        )
        self.teacher = teacher
        self.batch_adapter = batch_adapter
        self.teacher_policy = teacher_policy or FrozenTeacherPolicy()
        self.teacher_policy.prepare(self.teacher)

    @property
    def student(self) -> nn.Module:
        """Return the model registered by the shared Lightning base."""
        return self.model

    @property
    def algorithm(self) -> DistillationAlgorithm:
        """Return the algorithm registered as the base loss module."""
        return cast(DistillationAlgorithm, self.loss_fn)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run student-only inference."""
        return self.student(*args, **kwargs)

    def train(self, mode: bool = True) -> "DistillationLightningModule[BatchT]":
        """Set parent mode while preserving teacher policy mode."""
        super().train(mode)
        self.teacher_policy.set_mode(self.teacher)
        return self

    def on_fit_start(self) -> None:
        """Reapply teacher policy after strategy setup and checkpoint restore."""
        self.teacher_policy.prepare(self.teacher)

    def training_step(self, batch: BatchT, batch_idx: int) -> Tensor:
        """Run the selected algorithm and log every scalar contribution."""
        prepared = self._prepare_batch(batch)
        result = self.algorithm(
            self.teacher,
            self.student,
            batch,
            prepared,
            self.teacher_policy,
            batch_idx=batch_idx,
            epoch=self.current_epoch,
            global_step=self.global_step,
            device=self.device,
        )
        self._log_result(result)
        return result.total

    def validation_step(self, batch: BatchT, batch_idx: int) -> Any:
        """Run student-only validation without teacher or distillation losses."""
        del batch_idx
        return self._student_output(self._prepare_batch(batch))

    def test_step(self, batch: BatchT, batch_idx: int) -> Any:
        """Run student-only testing without teacher or distillation losses."""
        del batch_idx
        return self._student_output(self._prepare_batch(batch))

    def predict_step(self, batch: BatchT, batch_idx: int) -> Any:
        """Run student-only prediction."""
        del batch_idx
        return self._student_output(self._prepare_batch(batch))

    def student_state_dict(self) -> dict[str, Tensor]:
        """Return student-only deployable weights."""
        return self.student.state_dict()

    def load_student_state_dict(
        self, state_dict: dict[str, Tensor], strict: bool = True
    ) -> nn.modules.module._IncompatibleKeys:
        """Load student-only deployable weights into the registered student."""
        return self.student.load_state_dict(state_dict, strict=strict)

    def _prepare_batch(self, batch: BatchT) -> DistillationBatch:
        prepared = self.batch_adapter(batch)
        if not isinstance(prepared, DistillationBatch):
            raise TypeError("batch_adapter must return a DistillationBatch")
        return prepared

    def _student_output(self, batch: DistillationBatch) -> Any:
        return self.algorithm.student_only_forward(self.student, batch)

    def _log_result(self, result: DistillationResult) -> None:
        self.log("distillation/total", result.total, on_step=True, on_epoch=True, prog_bar=True)
        self.log_dict(
            {f"distillation/{name}/raw": value for name, value in result.raw_losses.items()},
            on_step=True,
            on_epoch=True,
        )
        self.log_dict(
            {f"distillation/{name}/weighted": value for name, value in result.weighted_losses.items()},
            on_step=True,
            on_epoch=True,
        )
