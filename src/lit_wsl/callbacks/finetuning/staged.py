"""Generic epoch-based fine-tuning for selected model modules."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite
import re
from typing import Any

from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks.finetuning import BaseFinetuning, multiplicative
from torch import nn

NEVER_STOP = -1


@dataclass(frozen=True, init=False)
class ModuleFinetuningSchedule:
    """Configure epoch-bounded finetuning for one module selection.

    Args:
        name: Stable name used in optimizer groups and checkpoint state.
        target_modules: Regular-expression patterns matched against fully
            qualified module names. Patterns use :func:`re.search` semantics.
        start_at_epoch: Epoch at which this schedule starts module fine-tuning.
        stop_at_epoch: Epoch at which this schedule stops. Use ``-1`` to keep
            fine-tuning until training ends. Reusing a module in a later
            schedule transfers parameter ownership to that stage.
        initial_lr: Optional learning rate for newly activated parameters. The
            value is capped to the base group learning rate when alignment is
            enabled.
        initial_lr_ratio: Ratio applied to the current base optimizer learning
            rate when ``initial_lr`` is not provided. It is evaluated when the
            stage first activates.
        lambda_func: Function applied at each later epoch to the previous
            module learning rate.
        train_bn: Whether BatchNorm parameters should remain trainable.
        optimizer_idx: Index of the optimizer that receives matching parameters.
            Overlapping schedules must use the same optimizer index.
    """

    name: str
    target_modules: Sequence[str]
    start_at_epoch: int = 0
    stop_at_epoch: int = NEVER_STOP
    initial_lr: float | None = None
    initial_lr_ratio: float = 0.1
    lambda_func: Callable[[int], float] = multiplicative
    train_bn: bool = True
    optimizer_idx: int = 0
    _patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        name: str,
        target_modules: Sequence[str],
        start_at_epoch: int = 0,
        initial_lr: float | None = None,
        initial_lr_ratio: float = 0.1,
        lambda_func: Callable[[int], float] = multiplicative,
        train_bn: bool = True,
        optimizer_idx: int = 0,
        stop_at_epoch: int = NEVER_STOP,
    ) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "target_modules", target_modules)
        object.__setattr__(self, "start_at_epoch", start_at_epoch)
        object.__setattr__(self, "stop_at_epoch", stop_at_epoch)
        object.__setattr__(self, "initial_lr", initial_lr)
        object.__setattr__(self, "initial_lr_ratio", initial_lr_ratio)
        object.__setattr__(self, "lambda_func", lambda_func)
        object.__setattr__(self, "train_bn", train_bn)
        object.__setattr__(self, "optimizer_idx", optimizer_idx)
        self.__post_init__()

    def __post_init__(self) -> None:
        """Validate and compile module selectors."""
        if not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not self.target_modules:
            raise ValueError("target_modules must be a non-empty sequence of regular expressions")
        if isinstance(self.start_at_epoch, bool):
            raise TypeError("start_at_epoch must be an integer")
        if not isinstance(self.start_at_epoch, int):
            raise TypeError("start_at_epoch must be an integer")
        if self.start_at_epoch < 0:
            raise ValueError("start_at_epoch must be non-negative")
        if isinstance(self.stop_at_epoch, bool):
            raise TypeError("stop_at_epoch must be an integer")
        if not isinstance(self.stop_at_epoch, int):
            raise TypeError("stop_at_epoch must be an integer")
        if self.stop_at_epoch < NEVER_STOP:
            raise ValueError("stop_at_epoch must be -1 or non-negative")
        if self.stop_at_epoch != NEVER_STOP and self.stop_at_epoch < self.start_at_epoch:
            raise ValueError("stop_at_epoch must not be less than start_at_epoch")
        if self.initial_lr is not None and (not isfinite(self.initial_lr) or self.initial_lr < 0):
            raise ValueError("initial_lr must be finite and non-negative")
        if not isfinite(self.initial_lr_ratio) or self.initial_lr_ratio < 0:
            raise ValueError("initial_lr_ratio must be finite and non-negative")
        if not callable(self.lambda_func):
            raise TypeError("lambda_func must be callable")
        if isinstance(self.optimizer_idx, bool):
            raise TypeError("optimizer_idx must be an integer")
        if self.optimizer_idx < 0:
            raise ValueError("optimizer_idx must be non-negative")

        patterns: list[re.Pattern[str]] = []
        for selector in self.target_modules:
            if not selector:
                raise ValueError("target_modules entries must be non-empty strings")
            try:
                patterns.append(re.compile(selector))
            except re.error as exc:
                raise ValueError(f"invalid target_modules regular expression: {selector!r}") from exc
        object.__setattr__(self, "target_modules", tuple(self.target_modules))
        object.__setattr__(self, "_patterns", tuple(patterns))

    def matches(self, module_name: str) -> bool:
        """Return whether a module name matches any configured selector."""
        return any(pattern.search(module_name) for pattern in self._patterns)


@dataclass
class _ResolvedModule:
    """Resolved module and the schedule that controls it."""

    settings: ModuleFinetuningSchedule
    name: str
    module: nn.Module


class StagedModuleFinetuning(BaseFinetuning):
    """Freeze unselected modules and finetune selected modules at configured epochs.

    Args:
        modules: One or more module fine-tuning schedules. Schedules with the
            same ``start_at_epoch`` form one active stage and retain their
            own learning rates. When schedules overlap, the latest active stage
            owns each parameter. Within one stage, a nested child owns overlap
            with its parent; equal-depth overlap is rejected. Overlap across
            optimizers is rejected.
        start_at_epoch: Epoch at which staged freezing begins. Use zero to
            apply selected freezing before optimizer creation. Later epochs
            leave selected modules trainable for warm-up.
        freeze_previous_stages: Freeze parameters from earlier finetuning starts
            when a later stage starts. Disable to retain cumulative unfreezing.
            Parameters shared by stages still transfer to the later owner.
        should_align: Cap initial and scheduled learning rates at the base group
            learning rate.
        verbose: Log module resolution and learning-rate changes.
        rounding: Decimal precision used in learning-rate logs.
    """

    def __init__(
        self,
        modules: Sequence[ModuleFinetuningSchedule] = (),
        *,
        freeze_previous_stages: bool = True,
        should_align: bool = True,
        verbose: bool = False,
        rounding: int = 12,
        start_at_epoch: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(modules, ModuleFinetuningSchedule):
            modules = (modules,)
        if not isinstance(modules, Sequence):
            raise TypeError("modules must be a sequence of ModuleFinetuningSchedule")
        if not all(isinstance(settings, ModuleFinetuningSchedule) for settings in modules):
            raise TypeError("modules entries must be ModuleFinetuningSchedule instances")

        names = [settings.name for settings in modules]
        if len(names) != len(set(names)):
            raise ValueError("module schedule names must be unique")
        if isinstance(start_at_epoch, bool):
            raise TypeError("start_at_epoch must be an integer")
        if start_at_epoch < 0:
            raise ValueError("start_at_epoch must be non-negative")
        if isinstance(rounding, bool) or rounding < 0:
            raise ValueError("rounding must be a non-negative integer")

        self.modules = tuple(modules)
        self.start_at_epoch = start_at_epoch
        self.freeze_previous_stages = freeze_previous_stages
        self.should_align = should_align
        self.verbose = verbose
        self.rounding = rounding
        self._resolved_modules: tuple[_ResolvedModule, ...] = ()
        self._model: nn.Module | None = None
        self._resolution_complete = False
        self._freeze_applied = False
        self._strategy_started = start_at_epoch == 0
        self._state: dict[str, dict[str, Any]] = {}
        self._optimizer_indices: dict[int, int] = {}

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Resolve selected modules and apply immediate freezing when configured."""
        if stage != "fit":
            return
        super().setup(trainer, pl_module, stage)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Restore optimizer metadata and remember optimizer identities."""
        invalid_optimizer_indices = sorted(
            {settings.optimizer_idx for settings in self.modules if settings.optimizer_idx >= len(trainer.optimizers)}
        )
        if invalid_optimizer_indices:
            raise ValueError(
                f"module schedules reference optimizer_idx values without an optimizer: {invalid_optimizer_indices}"
            )

        super().on_fit_start(trainer, pl_module)
        self._optimizer_indices = {id(optimizer): index for index, optimizer in enumerate(trainer.optimizers)}
        if self._strategy_started or trainer.current_epoch >= self.start_at_epoch:
            self._start_strategy(trainer.current_epoch)
            self._initialize_learning_rates(trainer.optimizers)
            self._restore_active_modules(trainer.current_epoch, trainer.optimizers)

    def freeze_before_training(self, pl_module: LightningModule) -> None:
        """Resolve eligible modules and freeze their parameters once."""
        if self._resolution_complete:
            return

        model = self._resolve_model(pl_module)
        if model is None:
            self._resolution_complete = True
            return

        self._model = model
        self._resolved_modules = self._resolve_modules(model)
        for resolved in self._resolved_modules:
            state_id = self._state_id(resolved)
            restored_state = self._state.get(state_id)
            state = self._new_state(resolved, resolved.settings.optimizer_idx)
            if isinstance(restored_state, dict):
                state.update({key: restored_state[key] for key in state if key in restored_state})
                if "learning_rate" not in restored_state:
                    state["learning_rate"] = restored_state.get("previous_lr")
            self._state[state_id] = state
            self._log(
                "Resolved %s as %s for schedule %s; %d parameters",
                resolved.name or "<root>",
                type(resolved.module).__name__,
                resolved.settings.name,
                self._parameter_count(resolved.module),
            )

        self._resolution_complete = True
        if self._strategy_started:
            self._start_strategy(0)
        else:
            self._prepare_warmup()

    def _prepare_warmup(self) -> None:
        """Freeze unselected modules and keep scheduled modules in warm-up."""
        if self._model is None:
            return
        self.freeze(self._model, train_bn=False)
        for resolved in self._resolved_modules:
            self._set_trainable(resolved)

    def _start_strategy(self, epoch: int) -> None:
        """Freeze the model once and restore schedules eligible at the boundary."""
        if self._freeze_applied:
            return
        if self._model is not None:
            self.freeze(self._model, train_bn=False)
        for resolved in self._resolved_modules:
            start_at_epoch = resolved.settings.start_at_epoch
            stop_at_epoch = resolved.settings.stop_at_epoch
            if start_at_epoch <= epoch and (stop_at_epoch == NEVER_STOP or epoch < stop_at_epoch):
                self._set_trainable(resolved)
        self._freeze_applied = True
        self._strategy_started = True
        self._log("Started staged module fine-tuning")

    def finetune_function(self, pl_module: LightningModule, epoch: int, optimizer: Any) -> None:
        """Start and stop scheduled module fine-tuning and update learning rates."""
        if not self._strategy_started and epoch < self.start_at_epoch:
            return
        self._start_strategy(epoch)
        optimizer_idx = self._optimizer_indices.get(id(optimizer), 0)
        resolved_for_optimizer = tuple(
            resolved for resolved in self._resolved_modules if resolved.settings.optimizer_idx == optimizer_idx
        )
        active_stage = self._active_stage(resolved_for_optimizer, epoch)
        self._initialize_optimizer_learning_rates(optimizer_idx, optimizer)

        for resolved in resolved_for_optimizer:
            state_id = self._state_id(resolved)
            state = self._state.setdefault(state_id, self._new_state(resolved, optimizer_idx))
            should_be_active = self._should_be_active(resolved, epoch, active_stage)
            if not should_be_active:
                self._deactivate_module(resolved, state, epoch, optimizer)
                continue

            if not state["active"]:
                self._activate_module(resolved, optimizer, state)
                state["last_epoch"] = epoch
                continue

            if state["last_epoch"] == epoch:
                continue
            self._update_learning_rate(resolved, optimizer, state, epoch)
            state["last_epoch"] = epoch

    def _store(
        self,
        pl_module: LightningModule,
        opt_idx: int,
        num_param_groups: int,
        current_param_groups: list[dict[str, Any]],
    ) -> None:
        """Snapshot optimizer groups after parameter ownership transitions."""
        del num_param_groups
        mapping = {parameter: name for name, parameter in pl_module.named_parameters()}
        self._internal_optimizer_metadata[opt_idx] = self._apply_mapping_to_param_groups(current_param_groups, mapping)

    def state_dict(self) -> dict[str, Any]:
        """Return optimizer and per-module state for checkpointing."""
        state = super().state_dict()
        state["module_states"] = dict(self._state)
        state["module_state_version"] = 4
        state["start_at_epoch"] = self.start_at_epoch
        state["strategy_started"] = self._strategy_started
        state["freeze_previous_stages"] = self.freeze_previous_stages
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer metadata and per-module state."""
        if state_dict["module_state_version"] != 4:
            raise ValueError(f"Unsupported module state version: {state_dict['module_state_version']!r}")

        module_states = state_dict["module_states"]
        if not isinstance(module_states, dict):
            raise TypeError("module_states must be a dictionary")
        self._state = dict(module_states)

        checkpoint_start = state_dict["start_at_epoch"]
        if isinstance(checkpoint_start, bool) or not isinstance(checkpoint_start, int) or checkpoint_start < 0:
            raise ValueError("start_at_epoch must be a non-negative integer")
        self.start_at_epoch = checkpoint_start

        checkpoint_started = state_dict["strategy_started"]
        if not isinstance(checkpoint_started, bool):
            raise TypeError("strategy_started must be a boolean")
        self._strategy_started = checkpoint_started

        checkpoint_freeze_previous = state_dict["freeze_previous_stages"]
        if not isinstance(checkpoint_freeze_previous, bool):
            raise TypeError("freeze_previous_stages must be a boolean")
        self.freeze_previous_stages = checkpoint_freeze_previous

        super().load_state_dict({"internal_optimizer_metadata": state_dict["internal_optimizer_metadata"]})

    @staticmethod
    def _resolve_model(pl_module: LightningModule) -> nn.Module | None:
        """Resolve the inner model or use the Lightning module itself."""
        model = getattr(pl_module, "model", None)
        if isinstance(model, nn.Module):
            return model
        if isinstance(pl_module, nn.Module):
            return pl_module
        return None

    def _resolve_modules(self, model: nn.Module) -> tuple[_ResolvedModule, ...]:
        """Resolve module matches and validate overlap ownership."""
        resolved: list[_ResolvedModule] = []

        for settings in self.modules:
            schedule_parameter_ids: set[int] = set()
            for module_name, module in model.named_modules():
                if not settings.matches(module_name):
                    continue
                if not isinstance(module, nn.Module):
                    self._log(
                        "Skipping %s for schedule %s: selected value is not an nn.Module", module_name, settings.name
                    )
                    continue

                parameter_ids = self._parameter_ids(module)
                if not parameter_ids:
                    self._log(
                        "Skipping %s for schedule %s: module has no weights", module_name or "<root>", settings.name
                    )
                    continue
                if parameter_ids <= schedule_parameter_ids:
                    self._log(
                        "Skipping %s for schedule %s: covered by an earlier module match",
                        module_name or "<root>",
                        settings.name,
                    )
                    continue

                resolved.append(_ResolvedModule(settings, module_name, module))
                schedule_parameter_ids.update(parameter_ids)

        self._validate_overlaps(resolved)
        return tuple(
            sorted(
                resolved,
                key=lambda item: (
                    item.settings.start_at_epoch,
                    self._module_depth(item.name),
                ),
            )
        )

    def _validate_overlaps(self, resolved: Sequence[_ResolvedModule]) -> None:
        """Reject parameter overlaps without a deterministic stage owner."""
        for index, first in enumerate(resolved):
            first_parameters = self._parameter_ids(first.module)
            for second in resolved[index + 1 :]:
                overlap = first_parameters & self._parameter_ids(second.module)
                if not overlap:
                    continue
                first_label = first.name or "<root>"
                second_label = second.name or "<root>"
                if first.settings.optimizer_idx != second.settings.optimizer_idx:
                    raise ValueError(
                        "overlapping schedules must use the same optimizer: "
                        f"{first.settings.name!r} selects {first_label!r} with optimizer "
                        f"{first.settings.optimizer_idx}, but {second.settings.name!r} selects "
                        f"{second_label!r} with optimizer {second.settings.optimizer_idx}"
                    )
                if (
                    first.settings.start_at_epoch != second.settings.start_at_epoch
                    or first.settings.stop_at_epoch != second.settings.stop_at_epoch
                ):
                    continue
                if self._module_contains(first.name, second.name) or self._module_contains(second.name, first.name):
                    continue
                raise ValueError(
                    "overlapping schedules in the same stage must select nested modules: "
                    f"{first.settings.name!r} selects {first_label!r}, and {second.settings.name!r} "
                    f"selects {second_label!r}"
                )

    @staticmethod
    def _module_contains(parent: str, child: str) -> bool:
        """Return whether one named module contains another named module."""
        return parent != child and (not parent or child.startswith(f"{parent}."))

    @staticmethod
    def _module_depth(module_name: str) -> int:
        """Return module depth in a fully-qualified module name."""
        return module_name.count(".") if module_name else -1

    def _activate_module(
        self,
        resolved: _ResolvedModule,
        optimizer: Any,
        state: dict[str, Any],
    ) -> None:
        """Start finetuning one module and attach its parameters to the optimizer."""
        self._set_trainable(resolved)
        parameters = [
            parameter
            for parameter in resolved.module.parameters(recurse=True)
            if parameter.requires_grad and self._numel(parameter) > 0
        ]
        state["active"] = True

        if not parameters:
            state["owns_group"] = False
            self._log(
                "Started finetuning %s for schedule %s; module has no trainable parameters",
                resolved.name or "<root>",
                resolved.settings.name,
            )
            return

        initial_lr = self._learning_rate_for_state(resolved, optimizer, state)
        group_id = self._group_id(resolved)
        group_options = self._move_parameters_to_new_group(optimizer, parameters)
        group_options.update({"params": parameters, "lr": initial_lr, self._group_marker: group_id})
        optimizer.add_param_group(group_options)
        state["owns_group"] = True
        state["group_id"] = group_id
        state["group_index"] = len(optimizer.param_groups) - 1
        state["previous_lr"] = float(initial_lr)
        state["learning_rate"] = float(initial_lr)
        self._log(
            "Added %s for schedule %s to optimizer group %d with lr=%s (%d parameters)",
            resolved.name or "<root>",
            resolved.settings.name,
            state["group_index"],
            round(float(initial_lr), self.rounding),
            len(parameters),
        )

    def _update_learning_rate(
        self,
        resolved: _ResolvedModule,
        optimizer: Any,
        state: dict[str, Any],
        epoch: int,
    ) -> None:
        """Advance one module-owned optimizer group's learning rate."""
        if not state["owns_group"] or state["previous_lr"] is None:
            return
        group_index = self._find_group_index(optimizer, state)
        if group_index is None:
            state["owns_group"] = False
            state["group_index"] = None
            self._log("Lost optimizer group for %s", resolved.name or "<root>")
            return

        next_lr = float(resolved.settings.lambda_func(epoch + 1)) * float(state["previous_lr"])
        if not isfinite(next_lr) or next_lr < 0:
            raise ValueError(
                f"lambda_func for schedule {resolved.settings.name!r} must return a finite non-negative value"
            )
        current_lr = float(optimizer.param_groups[0]["lr"])
        if self.should_align and next_lr > current_lr:
            next_lr = current_lr

        optimizer.param_groups[group_index]["lr"] = next_lr
        state["group_index"] = group_index
        state["previous_lr"] = next_lr
        state["learning_rate"] = next_lr
        self._log(
            "Updated %s for schedule %s at epoch %d to lr=%s",
            resolved.name or "<root>",
            resolved.settings.name,
            epoch,
            round(next_lr, self.rounding),
        )

    def _restore_active_modules(self, epoch: int, optimizers: Sequence[Any]) -> None:
        """Reconnect checkpointed module states for the stage active at resume."""
        active_stages: dict[int, int | None] = {}
        for optimizer_idx in range(len(optimizers)):
            resolved = tuple(item for item in self._resolved_modules if item.settings.optimizer_idx == optimizer_idx)
            active_stages[optimizer_idx] = self._active_stage(resolved, epoch)

        for resolved in self._resolved_modules:
            optimizer_idx = resolved.settings.optimizer_idx
            state = self._state.get(self._state_id(resolved))
            if state is None or optimizer_idx >= len(optimizers):
                continue

            optimizer = optimizers[optimizer_idx]
            self._initialize_optimizer_learning_rates(optimizer_idx, optimizer)
            should_be_active = self._should_be_active(resolved, epoch, active_stages[optimizer_idx])
            if not should_be_active:
                self._deactivate_module(resolved, state, epoch, optimizer)
                continue

            self._set_trainable(resolved)
            group_index = self._find_group_index(optimizer, state)
            state["group_index"] = group_index
            state["owns_group"] = group_index is not None
            state["active"] = group_index is not None

    def _active_stage(self, resolved: Sequence[_ResolvedModule], epoch: int) -> int | None:
        """Return the latest eligible finetuning start epoch for an optimizer."""
        eligible_epochs = [
            item.settings.start_at_epoch
            for item in resolved
            if item.settings.start_at_epoch <= epoch
            and (item.settings.stop_at_epoch == NEVER_STOP or epoch < item.settings.stop_at_epoch)
        ]
        return max(eligible_epochs, default=None)

    def _should_be_active(
        self,
        resolved: _ResolvedModule,
        epoch: int,
        active_stage: int | None,
    ) -> bool:
        """Return whether one resolved module belongs to the active stage."""
        start_at_epoch = resolved.settings.start_at_epoch
        stop_at_epoch = resolved.settings.stop_at_epoch
        if epoch < start_at_epoch:
            return False
        if stop_at_epoch != NEVER_STOP and epoch >= stop_at_epoch:
            return False
        return not self.freeze_previous_stages or start_at_epoch == active_stage

    def _deactivate_module(
        self,
        resolved: _ResolvedModule,
        state: dict[str, Any],
        epoch: int,
        optimizer: Any,
    ) -> None:
        """Freeze a resolved module when its finetuning window ends."""
        if not state["active"] and state.get("group_index") is None:
            return
        self.freeze(resolved.module, train_bn=resolved.settings.train_bn)
        group_index = self._find_group_index(optimizer, state)
        if group_index is not None:
            optimizer.param_groups.pop(group_index)
        state["active"] = False
        state["owns_group"] = False
        state["group_index"] = None
        state["last_epoch"] = epoch
        state["stopped_at_epoch"] = epoch
        state["frozen_at_epoch"] = epoch
        self._log(
            "Froze %s for completed schedule %s at epoch %d",
            resolved.name or "<root>",
            resolved.settings.name,
            epoch,
        )

    def _initialize_learning_rates(self, optimizers: Sequence[Any]) -> None:
        """Compute planned learning rates for every resolved module."""
        for optimizer_idx, optimizer in enumerate(optimizers):
            self._initialize_optimizer_learning_rates(optimizer_idx, optimizer)

    def _initialize_optimizer_learning_rates(self, optimizer_idx: int, optimizer: Any) -> None:
        """Ensure active schedule states exist without precomputing future rates."""
        del optimizer
        for resolved in self._resolved_modules:
            if resolved.settings.optimizer_idx != optimizer_idx:
                continue
            self._state.setdefault(self._state_id(resolved), self._new_state(resolved, optimizer_idx))

    def _learning_rate_for_state(
        self,
        resolved: _ResolvedModule,
        optimizer: Any,
        state: dict[str, Any],
    ) -> float:
        """Resolve and store a module state learning rate at activation time."""
        needs_initialization = not state.get("lr_initialized", False)
        learning_rate = state.get("learning_rate")
        if learning_rate is None:
            learning_rate = state.get("previous_lr")
        base_learning_rate = float(optimizer.param_groups[0]["lr"])
        if needs_initialization or learning_rate is None:
            configured_lr = resolved.settings.initial_lr
            learning_rate = (
                configured_lr if configured_lr is not None else base_learning_rate * resolved.settings.initial_lr_ratio
            )
            if self.should_align:
                learning_rate = min(float(learning_rate), base_learning_rate)

        learning_rate = float(learning_rate)
        if not isfinite(learning_rate) or learning_rate < 0:
            raise ValueError(
                f"initial learning rate for schedule {resolved.settings.name!r} must be finite and non-negative"
            )
        if needs_initialization:
            state["lr_initialized"] = True
            state["initial_lr"] = learning_rate
            state["previous_lr"] = learning_rate
        elif state.get("initial_lr") is None:
            state["initial_lr"] = learning_rate
        state["learning_rate"] = learning_rate
        if state["previous_lr"] is None:
            state["previous_lr"] = learning_rate
        return learning_rate

    @staticmethod
    def _set_trainable(resolved: _ResolvedModule) -> None:
        """Set selected trainability according to BatchNorm settings."""
        for module in resolved.module.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.track_running_stats = resolved.settings.train_bn
                for parameter in module.parameters(recurse=False):
                    parameter.requires_grad = resolved.settings.train_bn
                continue
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = True

    @staticmethod
    def _move_parameters_to_new_group(optimizer: Any, parameters: Sequence[nn.Parameter]) -> dict[str, Any]:
        """Detach selected parameters from existing groups and retain group options."""
        parameter_ids = {id(parameter) for parameter in parameters}
        source_group: dict[str, Any] | None = None
        for group in optimizer.param_groups:
            if source_group is None and any(id(parameter) in parameter_ids for parameter in group["params"]):
                source_group = group
            group["params"] = [parameter for parameter in group["params"] if id(parameter) not in parameter_ids]

        if source_group is None:
            return {}
        return {
            key: value
            for key, value in source_group.items()
            if key not in {"params", StagedModuleFinetuning._group_marker}
        }

    @staticmethod
    def _parameter_ids(module: nn.Module) -> set[int]:
        """Return identities for usable non-empty recursive parameters."""
        return {
            id(parameter)
            for parameter in module.parameters(recurse=True)
            if StagedModuleFinetuning._numel(parameter) > 0
        }

    @staticmethod
    def _parameter_count(module: nn.Module) -> int:
        """Count non-empty recursive parameters in a module."""
        return sum(StagedModuleFinetuning._numel(parameter) for parameter in module.parameters(recurse=True))

    @staticmethod
    def _numel(parameter: nn.Parameter) -> int:
        """Return parameter size, treating uninitialized parameters as empty."""
        try:
            return parameter.numel()
        except (RuntimeError, ValueError):
            return 0

    @staticmethod
    def _state_id(resolved: _ResolvedModule) -> str:
        return f"{resolved.settings.name}:{resolved.name}"

    @staticmethod
    def _group_id(resolved: _ResolvedModule) -> str:
        return f"lit-wsl:{resolved.settings.name}:{resolved.name}"

    @staticmethod
    def _find_group_index(optimizer: Any, state: dict[str, Any]) -> int | None:
        group_id = state.get("group_id")
        if not group_id:
            return None
        for index, group in enumerate(optimizer.param_groups):
            if group.get(StagedModuleFinetuning._group_marker) == group_id:
                return index
        return None

    @staticmethod
    def _new_state(resolved: _ResolvedModule, optimizer_idx: int) -> dict[str, Any]:
        configured_lr = resolved.settings.initial_lr
        return {
            "schedule": resolved.settings.name,
            "module": resolved.name,
            "optimizer_idx": optimizer_idx,
            "active": False,
            "owns_group": False,
            "group_id": None,
            "group_index": None,
            "configured_initial_lr": configured_lr,
            "initial_lr_ratio": resolved.settings.initial_lr_ratio,
            "lr_initialized": False,
            "initial_lr": configured_lr,
            "learning_rate": configured_lr,
            "previous_lr": configured_lr,
            "last_epoch": -1,
            "stopped_at_epoch": None,
            "frozen_at_epoch": None,
        }

    _group_marker = "lit_wsl_finetuning_id"

    def _log(self, message: str, *args: Any) -> None:
        """Log callback details when verbose mode is enabled."""
        if self.verbose:
            print(message % args)
