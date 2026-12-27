from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

from lightning.pytorch.strategies.launchers.launcher import _Launcher
from lightning.pytorch.trainer.connectors.signal_connector import _SIGNUM

if TYPE_CHECKING:
    from lightning.pytorch import Trainer

    from lit_wsl.testing.emulated_ddp_strategy import EmulatedDDPStrategy
    from lit_wsl.testing.sequential_distributed import SequentialDistributedContext


class _SequentialLauncher(_Launcher):
    def __init__(self, strategy: EmulatedDDPStrategy) -> None:
        self._strategy = strategy

    @property
    def is_interactive_compatible(self) -> bool:
        return True

    def launch(
        self,
        function: Callable[..., Any],
        *args: Any,
        trainer: Trainer | None = None,
        **kwargs: Any,
    ) -> Any:
        if trainer is None:
            raise RuntimeError("EmulatedDDPStrategy requires a Trainer launcher")

        from lit_wsl.testing.emulated_ddp_strategy import EmulatedDDPStrategy
        from lit_wsl.testing.sequential_distributed import SequentialDistributedContext

        function_name = getattr(function, "__name__", None)
        if not isinstance(function_name, str):
            raise TypeError("Trainer launch function must have a name")

        world_size = self._strategy.world_size
        rank_inputs = [deepcopy((trainer, args, kwargs)) for _ in range(world_size)]
        backend = self._strategy.process_group_backend or self._strategy._get_process_group_backend()
        context = SequentialDistributedContext(world_size, backend=backend)

        def run_rank(rank: int, sequential_context: SequentialDistributedContext) -> Any:
            rank_trainer, rank_args, rank_kwargs = rank_inputs[rank]
            rank_strategy = rank_trainer.strategy
            if not isinstance(rank_strategy, EmulatedDDPStrategy):
                raise TypeError("Rank Trainer does not use EmulatedDDPStrategy")
            rank_strategy._set_sequential_rank(rank, sequential_context)
            rank_function = getattr(rank_trainer, function_name)
            return rank_function(*rank_args, **rank_kwargs)

        results = context.run(run_rank)
        rank_zero_trainer = rank_inputs[0][0]
        self._restore_rank_zero_results(trainer, rank_zero_trainer)
        return deepcopy(results[0])

    def kill(self, signum: _SIGNUM) -> None:
        return None

    @staticmethod
    def _restore_rank_zero_results(trainer: Trainer, rank_zero_trainer: Trainer) -> None:
        original_module = trainer.lightning_module
        rank_zero_module = rank_zero_trainer.lightning_module
        if original_module is not None and rank_zero_module is not None:
            original_module.load_state_dict(rank_zero_module.state_dict(), strict=False)

        trainer.state = deepcopy(rank_zero_trainer.state)
        trainer.callback_metrics.update(deepcopy(rank_zero_trainer.callback_metrics))
        original_checkpoint = trainer.checkpoint_callback
        rank_zero_checkpoint = rank_zero_trainer.checkpoint_callback
        if (
            original_checkpoint is not None
            and rank_zero_checkpoint is not None
            and hasattr(original_checkpoint, "best_model_path")
            and hasattr(rank_zero_checkpoint, "best_model_path")
        ):
            cast(Any, original_checkpoint).best_model_path = rank_zero_checkpoint.best_model_path
