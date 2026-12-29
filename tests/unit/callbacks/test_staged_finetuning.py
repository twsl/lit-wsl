from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

from lit_wsl.callbacks.finetuning.staged import ModuleFinetuningSchedule, StagedModuleFinetuning


class _DummyLightningModule(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model


class _ModelWithEmptyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.empty = nn.Identity()
        self.head = nn.Linear(4, 1)


@pytest.mark.parametrize(
    ("kwargs", "exception", "match"),
    [
        ({"name": "", "target_modules": ["encoder"]}, ValueError, "name"),
        ({"name": "encoder", "target_modules": []}, ValueError, "target_modules"),
        ({"name": "encoder", "target_modules": ["["]}, ValueError, "regular expression"),
        (
            {"name": "encoder", "target_modules": ["encoder"], "start_at_epoch": 3, "stop_at_epoch": 2},
            ValueError,
            "not be less",
        ),
        ({"name": "encoder", "target_modules": ["encoder"], "start_at_epoch": -2}, ValueError, "start_at_epoch"),
        ({"name": "encoder", "target_modules": ["encoder"], "initial_lr": -0.1}, ValueError, "non-negative"),
        ({"name": "encoder", "target_modules": ["encoder"], "optimizer_idx": -1}, ValueError, "non-negative"),
    ],
)
def test_settings_reject_invalid_values(kwargs: dict[str, Any], exception: type[Exception], match: str) -> None:
    with pytest.raises(exception, match=match):
        ModuleFinetuningSchedule(**kwargs)


def test_callback_rejects_duplicate_schedule_names() -> None:
    settings = ModuleFinetuningSchedule("encoder", ["encoder"])

    with pytest.raises(ValueError, match="unique"):
        StagedModuleFinetuning([settings, settings])


@pytest.mark.parametrize(
    ("start_at_epoch", "exception"),
    [(True, TypeError), (-1, ValueError)],
)
def test_callback_rejects_invalid_start_epoch(start_at_epoch: Any, exception: type[Exception]) -> None:
    with pytest.raises(exception, match="start_at_epoch"):
        StagedModuleFinetuning(start_at_epoch=start_at_epoch)


def test_delayed_start_freezes_after_warmup_and_starts_finetuning_later() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=3, initial_lr=0.01)],
        start_at_epoch=2,
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([*encoder.parameters(), *head.parameters()], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert encoder.weight.requires_grad
    assert not head.weight.requires_grad
    assert all(
        id(parameter) in {id(item) for item in optimizer.param_groups[0]["params"]}
        for parameter in encoder.parameters()
    )

    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert not encoder.weight.requires_grad
    assert len(optimizer.param_groups) == 1

    callback.finetune_function(cast(Any, pl_module), 3, optimizer)

    assert encoder.weight.requires_grad
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.01)


def test_schedule_start_and_stop_epochs_bound_finetuning() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=1, stop_at_epoch=3)]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([*encoder.parameters(), *head.parameters()], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)
    assert not encoder.weight.requires_grad

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)
    assert encoder.weight.requires_grad

    callback.finetune_function(cast(Any, pl_module), 3, optimizer)
    assert not encoder.weight.requires_grad
    assert not head.weight.requires_grad


def test_equal_start_and_stop_epochs_never_finetune() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=0, stop_at_epoch=0, initial_lr=0.01)]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([*encoder.parameters(), *head.parameters()], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)
    callback.finetune_function(cast(Any, pl_module), 10, optimizer)

    assert not encoder.weight.requires_grad
    assert not head.weight.requires_grad
    assert len(optimizer.param_groups) == 1
    assert callback._state["encoder:encoder"]["active"] is False


def test_immediate_strategy_freezes_unselected_modules() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=0, initial_lr=0.01)]
    )

    callback.freeze_before_training(cast(Any, pl_module))

    assert encoder.weight.requires_grad
    assert not head.weight.requires_grad


def test_delayed_start_can_activate_first_stage_immediately() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=2, initial_lr=0.01)],
        start_at_epoch=2,
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([*encoder.parameters(), *head.parameters()], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)
    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert encoder.weight.requires_grad
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.01)


def test_freeze_skips_parameterless_module_and_resolves_regex_search() -> None:
    model = _ModelWithEmptyModule()
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("encoder", [r"coder$"], start_at_epoch=3),
            ModuleFinetuningSchedule("empty", [r"^empty$"], start_at_epoch=3),
        ]
    )

    callback.freeze_before_training(cast(Any, _DummyLightningModule(model)))

    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(not parameter.requires_grad for parameter in model.head.parameters())
    assert [resolved.name for resolved in callback._resolved_modules] == ["encoder"]
    assert set(callback._state) == {"encoder:encoder"}


def test_parent_match_deduplicates_matching_descendants() -> None:
    model = nn.Sequential(nn.Sequential(nn.Linear(4, 4)), nn.Linear(4, 1))
    callback = StagedModuleFinetuning([ModuleFinetuningSchedule("features", [r"^0$", r"^0\.0$"], start_at_epoch=1)])

    callback.freeze_before_training(cast(Any, _DummyLightningModule(model)))

    assert [resolved.name for resolved in callback._resolved_modules] == ["0"]


def test_modules_finetune_at_independent_epochs_with_independent_learning_rates() -> None:
    encoder = nn.Linear(4, 4)
    neck = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "neck": neck, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("encoder", [r"^encoder$"], 1, initial_lr=0.0),
            ModuleFinetuningSchedule(
                "neck",
                [r"^neck$"],
                2,
                initial_lr_ratio=0.05,
                lambda_func=lambda epoch: 2.0,
            ),
        ]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)
    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[1]["lr"] == 0.0
    assert all(parameter.requires_grad for parameter in encoder.parameters())
    assert all(not parameter.requires_grad for parameter in neck.parameters())

    callback.finetune_function(cast(Any, pl_module), 2, optimizer)
    callback.finetune_function(cast(Any, pl_module), 3, optimizer)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.1)
    assert callback._state["neck:neck"]["initial_lr"] == pytest.approx(0.05)
    assert callback._state["neck:neck"]["learning_rate"] == pytest.approx(0.1)
    assert callback._state["neck:neck"]["previous_lr"] == pytest.approx(0.1)


def test_one_regex_match_creates_one_state_and_group_per_module() -> None:
    feature_a = nn.Linear(4, 4)
    feature_b = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"feature_a": feature_a, "feature_b": feature_b, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning([ModuleFinetuningSchedule("features", [r"^feature_"], start_at_epoch=0)])
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)

    assert len(optimizer.param_groups) == 3
    assert set(callback._state) == {"features:feature_a", "features:feature_b"}
    assert all(state["active"] for state in callback._state.values())


def test_later_stage_freezes_earlier_modules_and_keeps_separate_head_rates() -> None:
    encoder = nn.Linear(4, 4)
    neck = nn.Linear(4, 4)
    detection_head = nn.Linear(4, 2)
    classification_head = nn.Linear(4, 3)
    base_head = nn.Linear(4, 1)
    model = nn.ModuleDict(
        {
            "encoder": encoder,
            "neck": neck,
            "detection_head": detection_head,
            "classification_head": classification_head,
            "base_head": base_head,
        }
    )
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("encoder", [r"^encoder$"], 1, initial_lr=0.01),
            ModuleFinetuningSchedule("neck", [r"^neck$"], 2, initial_lr=0.001),
            ModuleFinetuningSchedule("detection", [r"^detection_head$"], 2, initial_lr=0.02),
            ModuleFinetuningSchedule("classification", [r"^classification_head$"], 2, initial_lr=0.03),
        ]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(base_head.parameters(), lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert encoder.weight.requires_grad
    assert not neck.weight.requires_grad
    assert callback._state["encoder:encoder"]["learning_rate"] == pytest.approx(0.01)
    assert callback._state["neck:neck"]["learning_rate"] == pytest.approx(0.001)
    assert callback._state["detection:detection_head"]["learning_rate"] == pytest.approx(0.02)
    assert callback._state["classification:classification_head"]["learning_rate"] == pytest.approx(0.03)

    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert not encoder.weight.requires_grad
    assert neck.weight.requires_grad
    assert detection_head.weight.requires_grad
    assert classification_head.weight.requires_grad
    active_lrs = {
        state["schedule"]: optimizer.param_groups[state["group_index"]]["lr"]
        for state in callback._state.values()
        if state["active"] and state["owns_group"]
    }
    assert active_lrs == pytest.approx({"neck": 0.001, "detection": 0.02, "classification": 0.03})
    serialized_states = callback.state_dict()["module_states"]
    assert {state["schedule"] for state in serialized_states.values()} == {
        "encoder",
        "neck",
        "detection",
        "classification",
    }
    assert all(state["learning_rate"] is not None for state in serialized_states.values())


def test_cumulative_mode_keeps_earlier_stages_trainable() -> None:
    encoder = nn.Linear(4, 4)
    neck = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "neck": neck, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("encoder", [r"^encoder$"], 1, initial_lr=0.01),
            ModuleFinetuningSchedule("neck", [r"^neck$"], 2, initial_lr=0.001),
        ],
        freeze_previous_stages=False,
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)
    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert encoder.weight.requires_grad
    assert neck.weight.requires_grad
    assert callback._state["encoder:encoder"]["active"] is True
    assert callback._state["neck:neck"]["active"] is True


def test_parameters_already_in_optimizer_are_not_added_twice() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=0, initial_lr=0.01)]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([*encoder.parameters(), *head.parameters()], lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["params"] == list(head.parameters())
    assert optimizer.param_groups[1]["params"] == list(encoder.parameters())
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.01)
    assert callback._state["encoder:encoder"]["owns_group"] is True
    assert all(parameter.requires_grad for parameter in encoder.parameters())


def test_learning_rate_aligns_to_base_group() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule(
                "encoder",
                [r"^encoder$"],
                0,
                initial_lr=0.4,
                lambda_func=lambda epoch: 4.0,
            )
        ]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)
    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert optimizer.param_groups[1]["lr"] == 1.0


def test_batch_norm_respects_train_bn_setting() -> None:
    linear = nn.Linear(4, 4)
    batch_norm = nn.BatchNorm1d(4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": nn.Sequential(linear, batch_norm), "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning([ModuleFinetuningSchedule("encoder", [r"^encoder$"], 0, train_bn=False)])
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)

    assert linear.weight.requires_grad
    assert not batch_norm.weight.requires_grad
    assert len(optimizer.param_groups[1]["params"]) == 2


def test_staged_resume_freezes_previous_stage_and_activates_current_stage() -> None:
    settings = [
        ModuleFinetuningSchedule("encoder", [r"^encoder$"], 1, initial_lr=0.01),
        ModuleFinetuningSchedule("neck", [r"^neck$"], 2, initial_lr=0.002),
    ]
    encoder = nn.Linear(4, 4)
    neck = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "neck": neck, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(settings)
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    trainer = SimpleNamespace(optimizers=[optimizer], current_epoch=1)
    callback.on_train_epoch_start(cast(Any, trainer), cast(Any, pl_module))
    state = callback.state_dict()

    restored_encoder = nn.Linear(4, 4)
    restored_neck = nn.Linear(4, 4)
    restored_head = nn.Linear(4, 1)
    restored_model = nn.ModuleDict({"encoder": restored_encoder, "neck": restored_neck, "head": restored_head})
    restored_pl_module = _DummyLightningModule(restored_model)
    restored_callback = StagedModuleFinetuning(settings)
    restored_callback.load_state_dict(state)
    restored_callback.freeze_before_training(cast(Any, restored_pl_module))
    restored_optimizer = torch.optim.SGD(restored_head.parameters(), lr=0.1)
    restored_trainer = SimpleNamespace(optimizers=[restored_optimizer], current_epoch=2)

    restored_callback.on_fit_start(cast(Any, restored_trainer), cast(Any, restored_pl_module))
    restored_callback.on_train_epoch_start(cast(Any, restored_trainer), cast(Any, restored_pl_module))

    assert not restored_encoder.weight.requires_grad
    assert restored_neck.weight.requires_grad
    assert restored_callback._state["encoder:encoder"]["active"] is False
    assert restored_callback._state["neck:neck"]["active"] is True
    assert restored_optimizer.param_groups[1]["lr"] == pytest.approx(0.002)


def test_checkpoint_resume_reconnects_module_group_and_trainability() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    settings = ModuleFinetuningSchedule(
        "encoder",
        [r"^encoder$"],
        1,
        initial_lr=0.2,
        lambda_func=lambda epoch: 1.5,
    )
    callback = StagedModuleFinetuning([settings])
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)
    trainer = SimpleNamespace(optimizers=[optimizer], current_epoch=1)
    callback.on_train_epoch_start(cast(Any, trainer), cast(Any, pl_module))
    state = callback.state_dict()

    restored_encoder = nn.Linear(4, 4)
    restored_head = nn.Linear(4, 1)
    restored_model = nn.ModuleDict({"encoder": restored_encoder, "head": restored_head})
    restored_pl_module = _DummyLightningModule(restored_model)
    restored_callback = StagedModuleFinetuning([settings])
    restored_callback.load_state_dict(state)
    restored_callback.freeze_before_training(cast(Any, restored_pl_module))
    restored_optimizer = torch.optim.SGD(restored_head.parameters(), lr=1.0)
    restored_trainer = SimpleNamespace(optimizers=[restored_optimizer], current_epoch=2)

    restored_callback.on_fit_start(cast(Any, restored_trainer), cast(Any, restored_pl_module))

    assert len(restored_optimizer.param_groups) == 2
    assert all(parameter.requires_grad for parameter in restored_encoder.parameters())
    assert restored_callback._state["encoder:encoder"]["group_index"] == 1

    restored_callback.on_train_epoch_start(cast(Any, restored_trainer), cast(Any, restored_pl_module))

    assert restored_optimizer.param_groups[1]["lr"] == pytest.approx(0.3)


def test_staged_overlap_continues_one_head() -> None:
    neck = nn.Linear(4, 4)
    detection_head = nn.Linear(4, 2)
    classification_head = nn.Linear(4, 3)
    base_head = nn.Linear(4, 1)
    model = nn.ModuleDict(
        {
            "neck": neck,
            "detection_head": detection_head,
            "classification_head": classification_head,
            "base_head": base_head,
        }
    )
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule(
                "shared-stage",
                [r"^neck$", r"^detection_head$", r"^classification_head$"],
                start_at_epoch=1,
                initial_lr=0.01,
            ),
            ModuleFinetuningSchedule(
                "continued-head",
                [r"^detection_head$"],
                start_at_epoch=2,
                initial_lr=0.001,
            ),
        ]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(base_head.parameters(), lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert neck.weight.requires_grad
    assert detection_head.weight.requires_grad
    assert classification_head.weight.requires_grad

    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert not neck.weight.requires_grad
    assert detection_head.weight.requires_grad
    assert not classification_head.weight.requires_grad
    assert callback._state["continued-head:detection_head"]["active"] is True
    assert callback._state["continued-head:detection_head"]["learning_rate"] == pytest.approx(0.001)


@pytest.mark.parametrize("reverse_schedules", [False, True])
def test_staged_parent_child_overlap_is_declaration_order_independent(reverse_schedules: bool) -> None:
    shared_layer = nn.Linear(4, 4)
    head = nn.Linear(4, 2)
    model = nn.ModuleDict({"neck": nn.ModuleDict({"shared": shared_layer, "head": head})})
    pl_module = _DummyLightningModule(model)
    parent = ModuleFinetuningSchedule("parent", [r"^neck$"], start_at_epoch=1, initial_lr=0.01)
    child = ModuleFinetuningSchedule("child", [r"^neck\.head$"], start_at_epoch=2, initial_lr=0.001)
    schedules = [parent, child]
    if reverse_schedules:
        schedules.reverse()
    callback = StagedModuleFinetuning(schedules)
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)
    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert not shared_layer.weight.requires_grad
    assert head.weight.requires_grad
    assert callback._state["child:neck.head"]["active"] is True


@pytest.mark.parametrize("reverse_schedules", [False, True])
def test_same_stage_nested_modules_get_independent_groups(reverse_schedules: bool) -> None:
    shared_layer = nn.Linear(4, 4)
    head = nn.Linear(4, 2)
    model = nn.ModuleDict({"neck": nn.ModuleDict({"shared": shared_layer, "head": head})})
    pl_module = _DummyLightningModule(model)
    parent = ModuleFinetuningSchedule("parent", [r"^neck$"], start_at_epoch=1, initial_lr=0.01)
    child = ModuleFinetuningSchedule("child", [r"^neck\.head$"], start_at_epoch=1, initial_lr=0.001)
    schedules = [parent, child]
    if reverse_schedules:
        schedules.reverse()
    callback = StagedModuleFinetuning(schedules)
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    parent_group = optimizer.param_groups[callback._state["parent:neck"]["group_index"]]
    child_group = optimizer.param_groups[callback._state["child:neck.head"]["group_index"]]
    assert parent_group["params"] == list(shared_layer.parameters())
    assert child_group["params"] == list(head.parameters())
    assert parent_group["lr"] == pytest.approx(0.01)
    assert child_group["lr"] == pytest.approx(0.001)


def test_cumulative_parent_child_overlap_moves_only_child_parameters() -> None:
    shared_layer = nn.Linear(4, 4)
    head = nn.Linear(4, 2)
    model = nn.ModuleDict({"neck": nn.ModuleDict({"shared": shared_layer, "head": head})})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("parent", [r"^neck$"], start_at_epoch=1, initial_lr=0.01),
            ModuleFinetuningSchedule("child", [r"^neck\.head$"], start_at_epoch=2, initial_lr=0.001),
        ],
        freeze_previous_stages=False,
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)
    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert shared_layer.weight.requires_grad
    assert head.weight.requires_grad
    assert callback._state["parent:neck"]["active"] is True
    assert callback._state["child:neck.head"]["active"] is True
    parameter_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))


def test_same_stage_exact_overlap_is_rejected() -> None:
    model = nn.ModuleDict({"head": nn.Linear(4, 2)})
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("first", [r"^head$"], start_at_epoch=1),
            ModuleFinetuningSchedule("second", [r"^head$"], start_at_epoch=1),
        ]
    )

    with pytest.raises(ValueError, match="same stage"):
        callback.freeze_before_training(cast(Any, _DummyLightningModule(model)))


def test_cross_optimizer_overlap_is_rejected() -> None:
    model = nn.ModuleDict({"neck": nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))})
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule("parent", [r"^neck$"], start_at_epoch=1, optimizer_idx=0),
            ModuleFinetuningSchedule("child", [r"^neck\.0$"], start_at_epoch=2, optimizer_idx=1),
        ]
    )

    with pytest.raises(ValueError, match="same optimizer"):
        callback.freeze_before_training(cast(Any, _DummyLightningModule(model)))


def test_initial_lr_ratio_uses_base_lr_at_activation() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=1, initial_lr_ratio=0.1)]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)
    optimizer.param_groups[0]["lr"] = 0.5
    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.05)


def test_initial_lr_is_aligned_to_base_group() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=0, initial_lr=2.0)]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)

    callback.finetune_function(cast(Any, pl_module), 0, optimizer)

    assert optimizer.param_groups[1]["lr"] == pytest.approx(1.0)


def test_on_fit_start_rejects_unknown_optimizer_index() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=0, optimizer_idx=1)]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    trainer = SimpleNamespace(optimizers=[torch.optim.SGD(head.parameters(), lr=1.0)], current_epoch=0)

    with pytest.raises(ValueError, match="optimizer_idx"):
        callback.on_fit_start(cast(Any, trainer), cast(Any, pl_module))


def test_delayed_start_checkpoint_begins_freezing_after_resume() -> None:
    encoder = nn.Linear(4, 4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": encoder, "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=3, initial_lr=0.01)],
        start_at_epoch=2,
    )
    callback.freeze_before_training(cast(Any, pl_module))
    checkpoint_state = callback.state_dict()

    assert checkpoint_state["strategy_started"] is False
    assert encoder.weight.requires_grad

    restored_encoder = nn.Linear(4, 4)
    restored_head = nn.Linear(4, 1)
    restored_model = nn.ModuleDict({"encoder": restored_encoder, "head": restored_head})
    restored_pl_module = _DummyLightningModule(restored_model)
    restored_callback = StagedModuleFinetuning(
        [ModuleFinetuningSchedule("encoder", [r"^encoder$"], start_at_epoch=3, initial_lr=0.01)],
        start_at_epoch=2,
    )
    restored_callback.load_state_dict(checkpoint_state)
    restored_callback.freeze_before_training(cast(Any, restored_pl_module))
    restored_optimizer = torch.optim.SGD([*restored_encoder.parameters(), *restored_head.parameters()], lr=0.1)

    restored_callback.on_fit_start(
        cast(Any, SimpleNamespace(optimizers=[restored_optimizer], current_epoch=2)),
        cast(Any, restored_pl_module),
    )

    assert not restored_encoder.weight.requires_grad
    assert restored_callback._strategy_started is True
    restored_callback.finetune_function(cast(Any, restored_pl_module), 3, restored_optimizer)
    assert restored_encoder.weight.requires_grad


def test_checkpoint_resume_does_not_duplicate_overlap_handoff_parameters() -> None:
    settings = [
        ModuleFinetuningSchedule("first-head-stage", [r"^head$"], start_at_epoch=1, initial_lr=0.01),
        ModuleFinetuningSchedule("continued-head-stage", [r"^head$"], start_at_epoch=2, initial_lr=0.001),
    ]
    head = nn.Linear(4, 2)
    base_head = nn.Linear(4, 1)
    model = nn.ModuleDict({"head": head, "base_head": base_head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(settings)
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(base_head.parameters(), lr=0.1)

    callback.on_train_epoch_start(
        cast(Any, SimpleNamespace(optimizers=[optimizer], current_epoch=1)), cast(Any, pl_module)
    )
    callback.on_train_epoch_start(
        cast(Any, SimpleNamespace(optimizers=[optimizer], current_epoch=2)), cast(Any, pl_module)
    )
    checkpoint_state = callback.state_dict()

    restored_head = nn.Linear(4, 2)
    restored_base_head = nn.Linear(4, 1)
    restored_model = nn.ModuleDict({"head": restored_head, "base_head": restored_base_head})
    restored_pl_module = _DummyLightningModule(restored_model)
    restored_callback = StagedModuleFinetuning(settings)
    restored_callback.load_state_dict(checkpoint_state)
    restored_callback.freeze_before_training(cast(Any, restored_pl_module))
    restored_optimizer = torch.optim.SGD(restored_base_head.parameters(), lr=0.1)
    restored_callback.on_fit_start(
        cast(Any, SimpleNamespace(optimizers=[restored_optimizer], current_epoch=2)),
        cast(Any, restored_pl_module),
    )

    parameter_ids = [id(parameter) for group in restored_optimizer.param_groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))
    assert restored_callback._state["continued-head-stage:head"]["active"] is True


def test_overlapping_batch_norm_follows_active_stage_owner() -> None:
    linear = nn.Linear(4, 4)
    batch_norm = nn.BatchNorm1d(4)
    head = nn.Linear(4, 1)
    model = nn.ModuleDict({"encoder": nn.Sequential(linear, batch_norm), "head": head})
    pl_module = _DummyLightningModule(model)
    callback = StagedModuleFinetuning(
        [
            ModuleFinetuningSchedule(
                "encoder",
                [r"^encoder$"],
                start_at_epoch=1,
                initial_lr=0.01,
                train_bn=False,
            ),
            ModuleFinetuningSchedule(
                "batch-norm",
                [r"^encoder\.1$"],
                start_at_epoch=2,
                initial_lr=0.001,
                train_bn=True,
            ),
        ]
    )
    callback.freeze_before_training(cast(Any, pl_module))
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)

    callback.finetune_function(cast(Any, pl_module), 1, optimizer)

    assert linear.weight.requires_grad
    assert not batch_norm.weight.requires_grad
    assert batch_norm.track_running_stats is False

    callback.finetune_function(cast(Any, pl_module), 2, optimizer)

    assert not linear.weight.requires_grad
    assert batch_norm.weight.requires_grad
    assert batch_norm.track_running_stats is True
