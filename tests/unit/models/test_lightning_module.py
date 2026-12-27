from types import SimpleNamespace
from typing import Any, cast

from lightning.pytorch.trainer.states import RunningStage
import pytest
import torch
from torch import nn
from torchmetrics.classification import BinaryAccuracy

from lit_wsl.models import BaseLightningModule
from lit_wsl.training.augmentation import StageAugmentations
from lit_wsl.training.params import LightningModuleBackpropParams


class _LossWithSharedParameter(nn.Module):
    def __init__(self, parameter: nn.Parameter) -> None:
        super().__init__()
        self.shared = parameter


@pytest.mark.parametrize(
    ("model", "loss_fn", "message"),
    [
        (object(), nn.MSELoss(), "model must resolve"),
        (nn.Linear(2, 1), object(), "loss_fn must resolve"),
    ],
)
def test_constructor_rejects_non_module_components(
    model: Any,
    loss_fn: Any,
    message: str,
) -> None:
    with pytest.raises(TypeError, match=message):
        BaseLightningModule(
            model=model,
            loss_fn=loss_fn,
            weight_init_type=None,
        )


def test_get_parameters_deduplicates_shared_trainable_parameters() -> None:
    model = nn.Linear(2, 1)
    module = BaseLightningModule(
        model=model,
        loss_fn=_LossWithSharedParameter(cast(nn.Parameter, model.weight)),
        weight_init_type=None,
    )

    parameters = module.get_parameters()

    assert parameters == [model.weight, model.bias]


def test_configure_optimizers_rejects_non_optimizer_factory_result() -> None:
    module = BaseLightningModule(
        model=nn.Linear(2, 1),
        loss_fn=nn.MSELoss(),
        weight_init_type=None,
        backprop_params=LightningModuleBackpropParams(
            optimizer=lambda params, **kwargs: cast(Any, object()),
        ),
    )

    with pytest.raises(TypeError, match="must return a torch Optimizer"):
        module.configure_optimizers()


def test_configure_optimizers_rejects_modules_without_trainable_parameters() -> None:
    module = BaseLightningModule(
        model=nn.Identity(),
        loss_fn=nn.Identity(),
        weight_init_type=None,
    )

    with pytest.raises(ValueError, match="at least one trainable parameter"):
        module.configure_optimizers()


def test_metrics_are_cloned_for_each_stage() -> None:
    metric = BinaryAccuracy()
    module = BaseLightningModule(
        model=nn.Linear(2, 1),
        loss_fn=nn.BCEWithLogitsLoss(),
        metrics={"accuracy": metric},
        weight_init_type=None,
    )

    assert module.train_metrics is not module.valid_metrics
    assert module.valid_metrics is not module.test_metrics
    assert module.train_metrics["accuracy"] is not module.valid_metrics["accuracy"]


def test_transfer_hooks_select_and_cache_stage_specific_transforms() -> None:
    transforms = StageAugmentations(
        train=cast(Any, lambda value: value + 1),
        validate=cast(Any, lambda value: value * 2),
    )
    module = BaseLightningModule(
        model=nn.Identity(),
        loss_fn=nn.Identity(),
        weight_init_type=None,
        transforms=transforms,
    )
    module._trainer = cast(Any, SimpleNamespace(state=SimpleNamespace(stage=RunningStage.TRAINING)))

    training_value = module.on_before_batch_transfer(torch.tensor(1), 0)
    training_wrapper = module._current_transform_wrapper()
    module._trainer.state.stage = RunningStage.VALIDATING
    validating_value = module.on_before_batch_transfer(torch.tensor(3), 0)
    validating_wrapper = module._current_transform_wrapper()

    assert torch.equal(training_value, torch.tensor(2))
    assert torch.equal(validating_value, torch.tensor(6))
    assert training_wrapper is not validating_wrapper
