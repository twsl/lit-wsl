from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
import os
from threading import Condition, local
import traceback
from typing import Any, Protocol, TypeVar, cast
from unittest.mock import patch

from lightning.pytorch.utilities.rank_zero import rank_zero_only
from lightning_utilities.core.rank_zero import rank_zero_only as utilities_rank_zero_only
import torch
from torch import Tensor

ReturnType = TypeVar("ReturnType")
_MISSING_RESULT = object()


class _RankState(Protocol):
    rank: int


_PYTORCH_RANK_STATE = cast(_RankState, rank_zero_only)
_UTILITIES_RANK_STATE = cast(_RankState, utilities_rank_zero_only)


class _CompletedWork:
    def wait(self) -> bool:
        return True


class SequentialAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, context: SequentialDistributedContext, tensor: Tensor) -> Tensor:
        ctx.sequential_context = context
        output = [torch.empty_like(tensor) for _ in range(context.world_size)]
        context.all_gather(output, tensor)
        return torch.stack(output)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[None, Tensor]:
        if len(grad_outputs) != 1:
            raise RuntimeError("SequentialAllGather expects one output gradient")
        grad_output = grad_outputs[0]
        context = ctx.sequential_context
        gathered = [torch.empty_like(grad_output) for _ in range(context.world_size)]
        context.all_gather(gathered, grad_output.contiguous())
        output = torch.stack([rank_gradients[context.rank] for rank_gradients in gathered]).sum(dim=0)
        return None, output


@dataclass
class _CollectiveRound:
    name: str
    inputs: dict[int, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    results: dict[int, Any] | None = None


class SequentialDistributedContext:
    """Coordinate rank execution while sharing one physical accelerator.

    Worker threads execute one at a time. Every emulated torch.distributed
    collective yields the accelerator, waits for all virtual ranks, computes the
    real cross-rank result, and then resumes ranks in order.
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

    def __init__(self, world_size: int, *, backend: str = "gloo") -> None:
        if type(world_size) is not int:
            raise TypeError("world_size must be an integer")
        if world_size < 1:
            raise ValueError("world_size must be greater than 0")
        self.world_size = world_size
        self.backend = backend
        self._condition = Condition()
        self._thread_state = local()
        self._active_rank = 0
        self._finished_ranks: set[int] = set()
        self._collective_index: dict[int, int] = dict.fromkeys(range(world_size), 0)
        self._rounds: dict[int, _CollectiveRound] = {}
        self._error: BaseException | None = None
        self._error_traceback = ""
        self._original_environment = {key: os.environ.get(key) for key in self._ENVIRONMENT_KEYS}
        self._original_rank_zero_ranks = (_PYTORCH_RANK_STATE.rank, _UTILITIES_RANK_STATE.rank)
        self._original_cpu_rng_state = torch.get_rng_state().clone()
        self._original_cuda_rng_states = self._get_cuda_rng_states()
        initial_cpu_rng_state = torch.get_rng_state().clone()
        self._cpu_rng_states = [initial_cpu_rng_state.clone() for _ in range(world_size)]
        self._cuda_rng_states = [
            [state.clone() for state in self._original_cuda_rng_states]
            if self._original_cuda_rng_states is not None
            else None
            for _ in range(world_size)
        ]
        self._executing_rank: int | None = None

    @property
    def rank(self) -> int:
        rank = getattr(self._thread_state, "rank", None)
        if not isinstance(rank, int):
            raise TypeError("No sequential distributed rank is active in this thread")
        return rank

    def run(self, worker: Callable[[int, SequentialDistributedContext], ReturnType]) -> list[ReturnType]:
        results: list[ReturnType | object] = [_MISSING_RESULT] * self.world_size
        try:
            with self._patch_torch_distributed(), ThreadPoolExecutor(max_workers=self.world_size) as executor:
                futures = [executor.submit(self._run_rank, rank, worker, results) for rank in range(self.world_size)]
                for future in futures:
                    try:
                        future.result()
                    except _SequentialAbortError:
                        continue
        finally:
            self._restore_process_state()

        if self._error is not None:
            error = RuntimeError(f"Sequential distributed execution failed:\n{self._error_traceback}")
            error.__cause__ = self._error
            raise error
        return [cast(ReturnType, result) for result in results]

    def _run_rank(
        self,
        rank: int,
        worker: Callable[[int, SequentialDistributedContext], ReturnType],
        results: list[ReturnType | object],
    ) -> None:
        self._thread_state.rank = rank
        self._thread_state.initialized = True
        self._wait_for_turn(rank)
        try:
            result = worker(rank, self)
            if self._error is None:
                results[rank] = result
        except BaseException as error:
            self._abort(error)
            raise _SequentialAbortError from error
        finally:
            self._finish_rank(rank)

    def init_process_group(self, *args: Any, **kwargs: Any) -> None:
        self._thread_state.initialized = True

    def destroy_process_group(self, *args: Any, **kwargs: Any) -> None:
        self._thread_state.initialized = False

    def is_initialized(self) -> bool:
        return bool(getattr(self._thread_state, "initialized", False))

    def get_rank(self, *args: Any, **kwargs: Any) -> int:
        self._require_initialized()
        return self.rank

    def get_world_size(self, *args: Any, **kwargs: Any) -> int:
        self._require_initialized()
        return self.world_size

    def barrier(self, *args: Any, **kwargs: Any) -> None:
        self._collective("barrier", None, {})

    def broadcast(self, tensor: Tensor, src: int = 0, *args: Any, **kwargs: Any) -> None:
        outputs = self._collective("broadcast", self._copy(tensor), {"src": src})
        with torch.no_grad():
            tensor.copy_(outputs)

    def broadcast_object_list(
        self,
        object_list: list[Any],
        src: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        outputs = self._collective("broadcast_object", self._copy(object_list), {"src": src})
        object_list[:] = self._copy(outputs)

    def all_reduce(self, tensor: Tensor, op: Any = torch.distributed.ReduceOp.SUM, *args: Any, **kwargs: Any) -> Any:
        output = self._collective("all_reduce", self._copy(tensor), {"op": self._operation_name(op)})
        with torch.no_grad():
            tensor.copy_(output)
        return _CompletedWork() if kwargs.get("async_op") else None

    def reduce(
        self,
        tensor: Tensor,
        dst: int = 0,
        op: Any = torch.distributed.ReduceOp.SUM,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        output = self._collective("reduce", self._copy(tensor), {"dst": dst, "op": self._operation_name(op)})
        if self.rank == dst:
            with torch.no_grad():
                tensor.copy_(output)

    def all_gather(
        self,
        tensor_list: list[Tensor],
        tensor: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        outputs = self._collective("all_gather", self._copy(tensor), {})
        with torch.no_grad():
            for destination, source in zip(tensor_list, outputs, strict=True):
                destination.copy_(source)
        return _CompletedWork() if kwargs.get("async_op") else None

    def all_gather_into_tensor(
        self,
        output_tensor: Tensor,
        input_tensor: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        outputs = self._collective("all_gather_into_tensor", self._copy(input_tensor), {})
        with torch.no_grad():
            output_tensor.copy_(torch.cat(outputs, dim=0))
        return _CompletedWork() if kwargs.get("async_op") else None

    def all_gather_object(self, object_list: list[Any], obj: Any, *args: Any, **kwargs: Any) -> None:
        outputs = self._collective("all_gather_object", self._copy(obj), {})
        object_list[:] = self._copy(outputs)

    def reduce_scatter_tensor(
        self,
        output: Tensor,
        input: Tensor,
        op: Any = torch.distributed.ReduceOp.SUM,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        inputs = self._copy(input)
        chunk_count = len(input) // self.world_size
        payload = [inputs[rank * chunk_count : (rank + 1) * chunk_count] for rank in range(self.world_size)]
        output_payload = self._collective("reduce_scatter_tensor", payload, {"op": self._operation_name(op)})
        with torch.no_grad():
            output.copy_(output_payload)

    def _collective(self, name: str, value: Any, metadata: dict[str, Any]) -> Any:
        self._require_initialized()
        rank = self.rank
        collective_index = self._collective_index[rank]
        self._collective_index[rank] += 1

        with self._condition:
            collective_round = self._rounds.setdefault(collective_index, _CollectiveRound(name=name, metadata=metadata))
            if collective_round.name != name or collective_round.metadata != metadata:
                self._abort_locked(
                    RuntimeError(
                        f"Ranks reached different collectives at index {collective_index}: "
                        f"{collective_round.name}{collective_round.metadata} != {name}{metadata}"
                    )
                )
            collective_round.inputs[rank] = value
            if len(collective_round.inputs) == self.world_size:
                collective_round.results = self._compute_collective(collective_round)
                self._active_rank = 0
            else:
                self._active_rank = self._next_active_rank(rank)
            self._condition.notify_all()

            while self._error is None and (collective_round.results is None or self._active_rank != rank):
                self._condition.wait()
            if self._error is not None:
                raise _SequentialAbortError from self._error
            self._activate_rank(rank)
            results = collective_round.results
            if results is None:
                raise RuntimeError("Sequential collective completed without results")
            return self._copy(results[rank])

    def _compute_collective(self, collective_round: _CollectiveRound) -> dict[int, Any]:
        inputs = [collective_round.inputs[rank] for rank in range(self.world_size)]
        name = collective_round.name

        if name == "barrier":
            return dict.fromkeys(range(self.world_size))
        if name == "all_reduce":
            value = self._reduce_tensors(inputs, collective_round.metadata["op"])
            return {rank: self._copy(value) for rank in range(self.world_size)}
        if name == "reduce":
            value = self._reduce_tensors(inputs, collective_round.metadata["op"])
            return {rank: self._copy(value) for rank in range(self.world_size)}
        if name in {"all_gather", "all_gather_into_tensor", "all_gather_object"}:
            return {rank: self._copy(inputs) for rank in range(self.world_size)}
        if name in {"broadcast", "broadcast_object"}:
            value = self._copy(inputs[collective_round.metadata["src"]])
            return {rank: self._copy(value) for rank in range(self.world_size)}
        if name == "reduce_scatter_tensor":
            chunks = [
                self._reduce_tensors(
                    [inputs[source][rank] for source in range(self.world_size)], collective_round.metadata["op"]
                )
                for rank in range(self.world_size)
            ]
            return {rank: self._copy(chunks[rank]) for rank in range(self.world_size)}
        raise RuntimeError(f"Unsupported sequential collective: {name}")

    def _wait_for_turn(self, rank: int) -> None:
        with self._condition:
            while self._error is None and self._active_rank != rank:
                self._condition.wait()
            if self._error is not None:
                raise _SequentialAbortError from self._error
            self._activate_rank(rank)

    def _finish_rank(self, rank: int) -> None:
        with self._condition:
            self._finished_ranks.add(rank)
            if self._error is None:
                unfinished_round = next(
                    (
                        (index, collective_round)
                        for index, collective_round in self._rounds.items()
                        if collective_round.results is None
                        and any(finished_rank not in collective_round.inputs for finished_rank in self._finished_ranks)
                    ),
                    None,
                )
                if unfinished_round is not None:
                    index, collective_round = unfinished_round
                    self._abort_locked(
                        RuntimeError(
                            f"Rank {rank} finished before collective {index} "
                            f"{collective_round.name} was reached by all ranks"
                        )
                    )
            if self._active_rank == rank:
                self._active_rank = self._next_active_rank(rank)
            self._condition.notify_all()

    def _next_active_rank(self, rank: int) -> int:
        for offset in range(1, self.world_size + 1):
            candidate = (rank + offset) % self.world_size
            if candidate not in self._finished_ranks:
                return candidate
        return rank

    def _abort(self, error: BaseException) -> None:
        with self._condition:
            self._abort_locked(error)

    def _abort_locked(self, error: BaseException) -> None:
        if self._error is None:
            self._error = error
            self._error_traceback = "".join(traceback.format_exception(error))
        self._condition.notify_all()

    def _activate_rank(self, rank: int) -> None:
        if self._executing_rank == rank:
            return
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        if self._executing_rank is not None:
            self._cpu_rng_states[self._executing_rank] = torch.get_rng_state().clone()
            cuda_states = self._get_cuda_rng_states()
            if cuda_states is not None:
                self._cuda_rng_states[self._executing_rank] = cuda_states
                for index, rank_states in enumerate(self._cuda_rng_states):
                    if rank_states is None:
                        self._cuda_rng_states[index] = [state.clone() for state in cuda_states]

        torch.set_rng_state(self._cpu_rng_states[rank])
        cuda_states = self._cuda_rng_states[rank]
        if cuda_states is not None:
            self._set_cuda_rng_states(cuda_states)
        self._executing_rank = rank
        os.environ.update(
            {
                "RANK": str(rank),
                "LOCAL_RANK": str(rank),
                "WORLD_SIZE": str(self.world_size),
                "LOCAL_WORLD_SIZE": str(self.world_size),
                "NODE_RANK": "0",
                "GROUP_RANK": "0",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": "29500",
            }
        )
        _PYTORCH_RANK_STATE.rank = rank
        _UTILITIES_RANK_STATE.rank = rank

    def _require_initialized(self) -> None:
        if not self.is_initialized():
            raise RuntimeError("Default process group has not been initialized")

    def _restore_process_state(self) -> None:
        for key, value in self._original_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        _PYTORCH_RANK_STATE.rank, _UTILITIES_RANK_STATE.rank = self._original_rank_zero_ranks
        torch.set_rng_state(self._original_cpu_rng_state)
        if self._original_cuda_rng_states is not None:
            self._set_cuda_rng_states(self._original_cuda_rng_states)

    def _patch_torch_distributed(self) -> _DistributedPatches:
        return _DistributedPatches(self)

    @staticmethod
    def _get_cuda_rng_states() -> list[Tensor] | None:
        if not torch.cuda.is_initialized():
            return None
        return [state.clone() for state in torch.cuda.get_rng_state_all()]

    @staticmethod
    def _set_cuda_rng_states(states: list[Tensor]) -> None:
        torch.cuda.set_rng_state_all([state.clone() for state in states])

    @staticmethod
    def _copy(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.detach().clone()
        if isinstance(value, Mapping):
            return {key: SequentialDistributedContext._copy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [SequentialDistributedContext._copy(item) for item in value]
        if isinstance(value, tuple):
            return tuple(SequentialDistributedContext._copy(item) for item in value)
        return deepcopy(value)

    @classmethod
    def _reduce_tensors(cls, tensors: Sequence[Tensor], operation: str) -> Tensor:
        stacked = torch.stack(list(tensors))
        if operation in {"mean", "avg"}:
            return stacked.mean(dim=0)
        if operation == "sum":
            return stacked.sum(dim=0)
        if operation == "product":
            return stacked.prod(dim=0)
        if operation == "min":
            return stacked.amin(dim=0)
        if operation == "max":
            return stacked.amax(dim=0)
        if operation == "band":
            result = stacked[0].clone()
            for tensor in stacked[1:]:
                result.bitwise_and_(tensor)
            return result
        if operation == "bor":
            result = stacked[0].clone()
            for tensor in stacked[1:]:
                result.bitwise_or_(tensor)
            return result
        if operation == "bxor":
            result = stacked[0].clone()
            for tensor in stacked[1:]:
                result.bitwise_xor_(tensor)
            return result
        raise ValueError(f"Unsupported sequential reduction operation: {operation}")

    @staticmethod
    def _operation_name(operation: Any) -> str:
        name = operation if isinstance(operation, str) else getattr(operation, "name", str(operation))
        return str(name).lower().removeprefix("redoptype.")


class _DistributedPatches:
    def __init__(self, context: SequentialDistributedContext) -> None:
        self._patches = (
            patch.object(torch.distributed, "is_available", lambda: True),
            patch.object(torch.distributed, "is_initialized", context.is_initialized),
            patch.object(torch.distributed, "init_process_group", context.init_process_group),
            patch.object(torch.distributed, "destroy_process_group", context.destroy_process_group),
            patch.object(torch.distributed, "get_rank", context.get_rank),
            patch.object(torch.distributed, "get_world_size", context.get_world_size),
            patch.object(torch.distributed, "get_backend", lambda *args, **kwargs: context.backend),
            patch.object(torch.distributed, "get_node_local_rank", lambda *args, **kwargs: context.rank),
            patch.object(torch.distributed, "barrier", context.barrier),
            patch.object(torch.distributed, "broadcast", context.broadcast),
            patch.object(torch.distributed, "broadcast_object_list", context.broadcast_object_list),
            patch.object(torch.distributed, "all_reduce", context.all_reduce),
            patch.object(torch.distributed, "reduce", context.reduce),
            patch.object(torch.distributed, "all_gather", context.all_gather),
            patch.object(torch.distributed, "all_gather_into_tensor", context.all_gather_into_tensor),
            patch.object(torch.distributed, "all_gather_object", context.all_gather_object),
            patch.object(torch.distributed, "reduce_scatter_tensor", context.reduce_scatter_tensor),
        )

    def __enter__(self) -> None:
        for patcher in self._patches:
            patcher.__enter__()

    def __exit__(self, *args: Any) -> None:
        for patcher in reversed(self._patches):
            patcher.__exit__(*args)


class _SequentialAbortError(Exception):
    pass
