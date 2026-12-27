from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import timedelta
import os
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from lightning.fabric.plugins import CheckpointIO, ClusterEnvironment
from lightning.fabric.plugins.collectives.torch_collective import default_pg_timeout
from lightning.fabric.utilities.optimizer import _optimizers_to_device
from lightning.fabric.utilities.types import ReduceOp
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import Precision
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.strategies.strategy import Strategy, TBroadcast
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from lightning_utilities.core.rank_zero import rank_zero_only as utilities_rank_zero_only
import torch
from torch import Tensor

if TYPE_CHECKING:
    from lit_wsl.testing.sequential_distributed import SequentialDistributedContext


class _RankState(Protocol):
    rank: int


_PYTORCH_RANK_STATE = cast(_RankState, rank_zero_only)
_UTILITIES_RANK_STATE = cast(_RankState, utilities_rank_zero_only)


class EmulatedDDPStrategy(DDPStrategy):
    """Run DDP through cooperative virtual ranks on one physical device.

    Constructor arguments mirror ``DDPStrategy``. Repeated entries in
    ``parallel_devices`` define virtual ranks, while the shared device value is
    the single accelerator used for sequential execution.
    """

    _ENVIRONMENT_KEYS = (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "NODE_RANK",
        "GROUP_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    )

    def __init__(
        self,
        accelerator: Accelerator | None = None,
        parallel_devices: list[torch.device] | None = None,
        cluster_environment: ClusterEnvironment | None = None,
        checkpoint_io: CheckpointIO | None = None,
        precision_plugin: Precision | None = None,
        ddp_comm_state: object | None = None,
        ddp_comm_hook: Callable | None = None,
        ddp_comm_wrapper: Callable | None = None,
        model_averaging_period: int | None = None,
        process_group_backend: str | None = None,
        timeout: timedelta | None = default_pg_timeout,
        start_method: Literal["popen", "spawn", "fork", "forkserver"] = "popen",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            accelerator=accelerator,
            parallel_devices=parallel_devices,
            cluster_environment=cluster_environment,
            checkpoint_io=checkpoint_io,
            precision_plugin=precision_plugin,
            ddp_comm_state=ddp_comm_state,
            ddp_comm_hook=ddp_comm_hook,
            ddp_comm_wrapper=ddp_comm_wrapper,
            model_averaging_period=model_averaging_period,
            process_group_backend=process_group_backend,
            timeout=timeout,
            start_method=start_method,
            **kwargs,
        )
        self._emulated_global_rank = 0
        self._sequential_context: SequentialDistributedContext | None = None
        self._environment_active = False
        self._backward_sync_enabled = True
        self._original_environment: dict[str, str | None] | None = None
        self._original_rank_zero_ranks: tuple[int, int] | None = None

    @property
    def global_rank(self) -> int:
        return self._emulated_global_rank

    @property
    def local_rank(self) -> int:
        return self._emulated_global_rank

    @property
    def node_rank(self) -> int:
        return 0

    @property
    def world_size(self) -> int:
        num_processes = self.num_processes if self.parallel_devices else 1
        return num_processes * self.num_nodes

    @property
    def is_global_zero(self) -> bool:
        return self.global_rank == 0

    @property
    def root_device(self) -> torch.device:
        if self.parallel_devices is None or not self.parallel_devices:
            raise RuntimeError("EmulatedDDPStrategy requires parallel_devices")
        if any(device != self.parallel_devices[0] for device in self.parallel_devices[1:]):
            raise RuntimeError("EmulatedDDPStrategy requires one shared physical device")
        return self.parallel_devices[0]

    @property
    def distributed_sampler_kwargs(self) -> dict[str, Any]:
        return {"num_replicas": self.world_size, "rank": self.global_rank}

    def _configure_launcher(self) -> None:
        if not self.parallel_devices:
            raise ValueError("EmulatedDDPStrategy requires parallel_devices")
        if any(device != self.parallel_devices[0] for device in self.parallel_devices[1:]):
            raise ValueError("EmulatedDDPStrategy requires all virtual ranks to use one physical device")
        if self.num_nodes != 1:
            raise ValueError("EmulatedDDPStrategy supports exactly one node")

        from lit_wsl.testing.sequential_launcher import _SequentialLauncher

        self._launcher = _SequentialLauncher(self)

    def setup_environment(self) -> None:
        if self._sequential_context is None:
            self._save_environment()
        self._apply_environment()
        self._environment_active = True
        self.set_world_ranks()
        Strategy.setup_environment(self)

    def setup_distributed(self) -> None:
        return None

    def setup(self, trainer: Trainer) -> None:
        accelerator = self.accelerator
        if accelerator is None:
            raise RuntimeError("EmulatedDDPStrategy requires an accelerator")
        accelerator.setup(trainer)

        model = self.model
        if model is None:
            raise RuntimeError("EmulatedDDPStrategy requires a connected model")
        if trainer.state.fn == TrainerFn.FITTING and self._layer_sync is not None:
            model = self._layer_sync.apply(model)
        self.model = self.precision_plugin.convert_module(model)
        self.model_to_device()
        self._synchronize_module_state()

        if trainer.state.fn == TrainerFn.FITTING:
            self.setup_optimizers(trainer)
        self.setup_precision_plugin()
        if trainer.state.fn == TrainerFn.FITTING:
            _optimizers_to_device(self.optimizers, self.root_device)

    def configure_ddp(self) -> None:
        return None

    def training_step(self, *args: Any, **kwargs: Any) -> Any:
        self._synchronize_module_buffers()
        return Strategy.training_step(self, *args, **kwargs)

    def set_world_ranks(self) -> None:
        if not self._environment_active and self._sequential_context is None:
            return
        if self._sequential_context is None:
            self._save_rank_zero_ranks()
        _PYTORCH_RANK_STATE.rank = self.global_rank
        _UTILITIES_RANK_STATE.rank = self.global_rank

    def _set_sequential_rank(self, rank: int, context: SequentialDistributedContext) -> None:
        if not 0 <= rank < self.world_size:
            raise ValueError("rank must be a valid DDP virtual rank")
        self._emulated_global_rank = rank
        self._sequential_context = context
        if self.cluster_environment is not None:
            self.cluster_environment.set_global_rank(rank)
            self.cluster_environment.set_world_size(self.world_size)

    def all_gather(self, tensor: Tensor, group: Any | None = None, sync_grads: bool = False) -> Tensor:
        if self._sequential_context is None:
            return torch.stack([tensor] * self.world_size)
        if sync_grads:
            from lit_wsl.testing.sequential_distributed import SequentialAllGather

            return SequentialAllGather.apply(self._sequential_context, tensor)
        output = [torch.empty_like(tensor) for _ in range(self.world_size)]
        self._sequential_context.all_gather(output, tensor)
        return torch.stack(output)

    def barrier(self, *args: Any, **kwargs: Any) -> None:
        if self._sequential_context is not None:
            self._sequential_context.barrier(*args, **kwargs)

    def broadcast(self, obj: TBroadcast, src: int = 0) -> TBroadcast:
        if not 0 <= src < self.world_size:
            raise ValueError("src must be a valid virtual rank")
        if self._sequential_context is None:
            return obj
        if isinstance(obj, Tensor):
            self._sequential_context.broadcast(obj, src=src)
            return obj
        object_list = [obj]
        self._sequential_context.broadcast_object_list(object_list, src=src)
        return object_list[0]

    def reduce_boolean_decision(self, decision: bool, all: bool = True) -> bool:
        if self._sequential_context is None:
            return decision
        value = torch.tensor(int(decision), device=self.root_device)
        operation = "product" if all else "max"
        return bool(self.reduce(value, reduce_op=operation).item())

    def reduce(
        self,
        tensor: Tensor | Any,
        group: Any | None = None,
        reduce_op: ReduceOp | str | None = "mean",
    ) -> Tensor | Any:
        if not isinstance(tensor, Tensor):
            return tensor

        operation = self._reduce_operation_name(reduce_op)
        if self._sequential_context is not None:
            output = tensor.clone()
            self._sequential_context.all_reduce(output, op=operation)
            return output
        if operation in {"mean", "avg"}:
            return tensor
        if operation == "sum":
            return tensor * self.world_size
        if operation == "min":
            return tensor
        if operation == "max":
            return tensor
        if operation == "product":
            return tensor**self.world_size
        raise ValueError(f"Unsupported emulated reduction operation: {reduce_op}")

    @contextmanager
    def block_backward_sync(self) -> Generator[None, None, None]:
        previous = self._backward_sync_enabled
        self._backward_sync_enabled = False
        try:
            yield
        finally:
            self._backward_sync_enabled = previous

    def post_backward(self, closure_loss: Tensor) -> None:
        if self._sequential_context is None or self.lightning_module is None or not self._backward_sync_enabled:
            return

        parameters = list(self.lightning_module.parameters())
        gradient_mask = [parameter.grad is not None for parameter in parameters]
        gathered_masks: list[list[bool]] = [[] for _ in range(self.world_size)]
        self._sequential_context.all_gather_object(gathered_masks, gradient_mask)
        masks_differ = any(mask != gathered_masks[0] for mask in gathered_masks[1:])
        if masks_differ and not self._ddp_kwargs.get("find_unused_parameters", False):
            raise RuntimeError("Distributed ranks computed different gradients; enable find_unused_parameters")

        for index, parameter in enumerate(parameters):
            if not any(mask[index] for mask in gathered_masks):
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            self._sequential_context.all_reduce(parameter.grad, op="sum")
            parameter.grad.div_(self.world_size)

    def teardown(self) -> None:
        try:
            if self.accelerator is not None:
                Strategy.teardown(self)
        finally:
            if self._sequential_context is None:
                self._restore_environment()
                self._restore_rank_zero_ranks()
            self._environment_active = False

    def _synchronize_module_state(self) -> None:
        if self._sequential_context is None or self.lightning_module is None:
            return
        for value in self.lightning_module.state_dict().values():
            self._sequential_context.broadcast(value, src=0)

    def _synchronize_module_buffers(self) -> None:
        if (
            self._sequential_context is None
            or self.lightning_module is None
            or not self._ddp_kwargs.get("broadcast_buffers", True)
        ):
            return
        for buffer in self.lightning_module.buffers():
            self._sequential_context.broadcast(buffer, src=0)

    def _apply_environment(self) -> None:
        values = {
            "RANK": str(self.global_rank),
            "LOCAL_RANK": str(self.local_rank),
            "WORLD_SIZE": str(self.world_size),
            "LOCAL_WORLD_SIZE": str(self.world_size),
            "NODE_RANK": "0",
            "GROUP_RANK": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29500",
        }
        os.environ.update(values)

    def _save_environment(self) -> None:
        if self._original_environment is None:
            self._original_environment = {key: os.environ.get(key) for key in self._ENVIRONMENT_KEYS}

    def _restore_environment(self) -> None:
        if self._original_environment is None:
            return
        for key, value in self._original_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._original_environment = None

    def _save_rank_zero_ranks(self) -> None:
        if self._original_rank_zero_ranks is None:
            self._original_rank_zero_ranks = (_PYTORCH_RANK_STATE.rank, _UTILITIES_RANK_STATE.rank)

    def _restore_rank_zero_ranks(self) -> None:
        if self._original_rank_zero_ranks is None:
            return
        rank, utilities_rank = self._original_rank_zero_ranks
        _PYTORCH_RANK_STATE.rank = rank
        _UTILITIES_RANK_STATE.rank = utilities_rank
        self._original_rank_zero_ranks = None

    @staticmethod
    def _reduce_operation_name(reduce_op: ReduceOp | str | None) -> str:
        if reduce_op is None:
            return "sum"
        name = reduce_op if isinstance(reduce_op, str) else getattr(reduce_op, "name", str(reduce_op))
        return str(name).lower().removeprefix("redoptype.")
