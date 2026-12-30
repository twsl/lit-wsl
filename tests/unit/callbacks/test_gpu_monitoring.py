from types import SimpleNamespace

from lightning.pytorch.utilities.exceptions import MisconfigurationException
import pytest

from lit_wsl.callbacks.gpu_monitoring import NvidiaGPUStatsMonitor


def test_init_raises_when_nvidia_smi_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lit_wsl.callbacks.gpu_monitoring.shutil.which", lambda binary: None)

    with pytest.raises(MisconfigurationException):
        NvidiaGPUStatsMonitor()


def test_get_gpu_ids_respects_cuda_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3, 5, 7")

    gpu_ids = NvidiaGPUStatsMonitor._get_gpu_ids([0, 2])

    assert gpu_ids == ["3", "7"]


def test_parse_gpu_stats_maps_keys_and_devices() -> None:
    logs = NvidiaGPUStatsMonitor._parse_gpu_stats(
        device_ids=[0, 2],
        stats=[[10.0, 20.0], [30.0, 40.0]],
        keys=[("utilization.gpu", "%"), ("memory.used", "MB")],
    )

    assert logs["device_id: 0/utilization.gpu (%)"] == 10.0
    assert logs["device_id: 0/memory.used (MB)"] == 20.0
    assert logs["device_id: 2/utilization.gpu (%)"] == 30.0
    assert logs["device_id: 2/memory.used (MB)"] == 40.0


def test_get_gpu_ids_rejects_out_of_range_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        NvidiaGPUStatsMonitor._get_gpu_ids([3])


def test_parse_gpu_stats_rejects_malformed_row_count() -> None:
    with pytest.raises(ValueError, match="unexpected number of GPU rows"):
        NvidiaGPUStatsMonitor._parse_gpu_stats(
            device_ids=[0, 2],
            stats=[[10.0]],
            keys=[("utilization.gpu", "%")],
        )


def test_parse_gpu_stats_rejects_malformed_column_count() -> None:
    with pytest.raises(ValueError, match="unexpected number of GPU metric columns"):
        NvidiaGPUStatsMonitor._parse_gpu_stats(
            device_ids=[0],
            stats=[[10.0]],
            keys=[("utilization.gpu", "%"), ("memory.used", "MB")],
        )


def test_parse_gpu_stats_returns_empty_for_no_keys() -> None:
    assert NvidiaGPUStatsMonitor._parse_gpu_stats(device_ids=[0], stats=[], keys=[]) == {}


def test_stat_keys_follow_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lit_wsl.callbacks.gpu_monitoring.shutil.which", lambda binary: "/usr/bin/nvidia-smi")
    callback = NvidiaGPUStatsMonitor(
        memory_utilization=False,
        gpu_utilization=True,
        fan_speed=True,
        temperature=False,
    )

    assert callback._get_gpu_stat_keys() == [("utilization.gpu", "%")]
    assert callback._get_gpu_device_stat_keys() == [("fan.speed", "%")]


def test_get_gpu_stats_uses_nvml_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lit_wsl.callbacks.gpu_monitoring.shutil.which", lambda binary: "/usr/bin/nvidia-smi")
    callback = NvidiaGPUStatsMonitor()

    fake_nvml = SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlDeviceGetUtilizationRates=lambda handle: SimpleNamespace(gpu=42, memory=17),
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(
            used=1024 * 1024 * 512,
            free=1024 * 1024 * 1536,
        ),
    )

    callback._nvml = fake_nvml
    callback._nvml_handles = [object()]
    monkeypatch.setattr(
        "lit_wsl.callbacks.gpu_monitoring.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("nvidia-smi should not be called")),
    )

    stats = callback._get_gpu_stats(["utilization.gpu", "memory.used", "memory.free", "utilization.memory"])

    assert stats == [[42.0, 512.0, 1536.0, 17.0]]
