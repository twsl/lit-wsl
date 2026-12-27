import inspect
import os

from lightning.fabric.plugins.environments import LightningEnvironment
from lightning.pytorch.accelerators import CPUAccelerator
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from lightning_utilities.core.rank_zero import rank_zero_only as utilities_rank_zero_only
import pytest
import torch

from lit_wsl.testing.emulated_ddp_strategy import EmulatedDDPStrategy
from lit_wsl.testing.sequential_distributed import SequentialDistributedContext


def test_matches_ddp_strategy_constructor_api() -> None:
    ddp_parameters = inspect.signature(DDPStrategy).parameters
    emulated_parameters = inspect.signature(EmulatedDDPStrategy).parameters

    assert list(emulated_parameters) == list(ddp_parameters)
    for name, ddp_parameter in ddp_parameters.items():
        emulated_parameter = emulated_parameters[name]
        assert emulated_parameter.kind is ddp_parameter.kind
        assert emulated_parameter.default == ddp_parameter.default
    assert not hasattr(EmulatedDDPStrategy, "run_sequential")


@pytest.mark.parametrize("world_size", [1, 4])
def test_exposes_virtual_topology(world_size: int) -> None:
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * world_size)

    assert isinstance(strategy, DDPStrategy)
    assert strategy.global_rank == 0
    assert strategy.local_rank == 0
    assert strategy.node_rank == 0
    assert strategy.world_size == world_size
    assert strategy.is_global_zero
    assert strategy.distributed_sampler_kwargs == {"num_replicas": world_size, "rank": 0}


def test_uses_only_one_physical_device() -> None:
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)

    strategy._configure_launcher()

    assert strategy.root_device == torch.device("cpu")
    assert strategy.launcher is not None


def test_rejects_different_physical_devices() -> None:
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu"), torch.device("meta")])

    with pytest.raises(ValueError, match="one physical device"):
        strategy._configure_launcher()


def test_rejects_missing_physical_devices() -> None:
    strategy = EmulatedDDPStrategy()

    with pytest.raises(ValueError, match="parallel_devices"):
        strategy._configure_launcher()


def test_rejects_multiple_virtual_nodes() -> None:
    strategy = EmulatedDDPStrategy()
    strategy.parallel_devices = [torch.device("cpu")]
    strategy.num_nodes = 2

    with pytest.raises(ValueError, match="exactly one node"):
        strategy._configure_launcher()


def test_emulates_identical_peer_collectives() -> None:
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)
    tensor = torch.tensor([1.0, 2.0])

    assert torch.equal(strategy.reduce(tensor, reduce_op="mean"), tensor)
    assert torch.equal(strategy.reduce(tensor, reduce_op="sum"), tensor * 4)
    assert torch.equal(strategy.reduce(tensor, reduce_op="product"), tensor**4)
    assert torch.equal(strategy.all_gather(tensor), torch.stack([tensor] * 4))
    assert strategy.broadcast("payload", src=3) == "payload"
    assert strategy.reduce_boolean_decision(True)
    assert not strategy.reduce_boolean_decision(False)
    assert strategy.barrier("test") is None


def test_rejects_invalid_collective_arguments() -> None:
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)

    with pytest.raises(ValueError, match="valid virtual rank"):
        strategy.broadcast("payload", src=4)
    with pytest.raises(ValueError, match="Unsupported emulated reduction"):
        strategy.reduce(torch.tensor(1), reduce_op="invalid")


def test_sequential_context_replays_raw_torch_distributed_collectives() -> None:
    def worker(rank: int, context: SequentialDistributedContext) -> tuple[int, int, list[int]]:
        torch.distributed.init_process_group(backend="gloo")
        assert context.rank == rank
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        value = torch.tensor(rank)
        torch.distributed.all_reduce(value)
        gathered = [torch.empty_like(value) for _ in range(world_size)]
        torch.distributed.all_gather(gathered, torch.tensor(rank))
        torch.distributed.barrier()
        assert torch.distributed.is_initialized()
        torch.distributed.destroy_process_group()
        assert not torch.distributed.is_initialized()
        return rank, int(value), [int(item) for item in gathered]

    results = SequentialDistributedContext(4).run(worker)

    assert results == [
        (0, 6, [0, 1, 2, 3]),
        (1, 6, [0, 1, 2, 3]),
        (2, 6, [0, 1, 2, 3]),
        (3, 6, [0, 1, 2, 3]),
    ]
    assert not torch.distributed.is_initialized()


def test_strategy_all_gather_syncs_gradients() -> None:
    def worker(rank: int, context: SequentialDistributedContext) -> tuple[list[float], float]:
        strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)
        strategy._set_sequential_rank(rank, context)
        value = torch.tensor([float(rank)], requires_grad=True)

        gathered = strategy.all_gather(value, sync_grads=True)
        gathered.sum().backward()

        gradient = value.grad
        assert gradient is not None
        return gathered.detach().flatten().tolist(), float(gradient.item())

    results = SequentialDistributedContext(4).run(worker)

    assert results == [([0.0, 1.0, 2.0, 3.0], 4.0)] * 4


def test_sequential_context_propagates_worker_errors() -> None:
    def worker(rank: int, context: SequentialDistributedContext) -> int:
        torch.distributed.barrier()
        if context.rank == 2:
            raise RuntimeError("rank two failed")
        return rank

    with pytest.raises(RuntimeError, match="rank two failed"):
        SequentialDistributedContext(4).run(worker)


def test_sequential_context_rejects_skipped_collective() -> None:
    def worker(rank: int, context: SequentialDistributedContext) -> int:
        if context.rank == 0:
            torch.distributed.barrier()
        return rank

    with pytest.raises(RuntimeError, match="finished before collective"):
        SequentialDistributedContext(2).run(worker)


def test_setup_environment_exposes_virtual_rank_and_restores_process_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RANK", "original-rank")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    original_rank = getattr(rank_zero_only, "rank", 0)
    original_utilities_rank = getattr(utilities_rank_zero_only, "rank", 0)
    strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)
    strategy.accelerator = CPUAccelerator()
    strategy.cluster_environment = LightningEnvironment()

    strategy.setup_environment()

    assert os.environ["RANK"] == "0"
    assert os.environ["LOCAL_RANK"] == "0"
    assert os.environ["WORLD_SIZE"] == "4"
    assert os.environ["LOCAL_WORLD_SIZE"] == "4"
    assert getattr(rank_zero_only, "rank", 0) == 0
    assert getattr(utilities_rank_zero_only, "rank", 0) == 0
    assert not torch.distributed.is_initialized()

    strategy.teardown()

    assert os.environ["RANK"] == "original-rank"
    assert "WORLD_SIZE" not in os.environ
    assert getattr(rank_zero_only, "rank", 0) == original_rank
    assert getattr(utilities_rank_zero_only, "rank", 0) == original_utilities_rank
