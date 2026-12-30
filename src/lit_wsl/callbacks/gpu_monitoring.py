"""NVIDIA GPU metrics callback for Lightning training."""

import csv
import importlib
import io
import os
import shutil
import subprocess  # nosec
import time
from typing import Any

from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.accelerators import CUDAAccelerator
from lightning.pytorch.utilities import rank_zero_only
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from lightning.pytorch.utilities.parsing import AttributeDict
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch


class NvidiaGPUStatsMonitor(Callback):
    """Monitor NVIDIA GPU metrics during Lightning training.

    This callback requires an NVIDIA driver, CUDA accelerator, and configured Lightning logger.
    Metrics are collected with ``nvidia-smi --query-gpu`` and logged at the start and end of batches.

    Args:
        memory_utilization: Monitor used, free, and utilization memory metrics.
        gpu_utilization: Monitor GPU utilization percentage.
        intra_step_time: Monitor elapsed time for each training batch.
        inter_step_time: Monitor elapsed time between consecutive training batches.
        fan_speed: Monitor fan speed percentage.
        temperature: Monitor GPU and memory temperatures in degrees Celsius.

    Raises:
        MisconfigurationException: NVIDIA driver is unavailable, CUDA is unavailable, or the trainer has no logger.

    Supported nvidia-smi queries include:

    - **fan.speed** - The fan speed value is the percent of maximum speed that the device's fan is currently
      intended to run at. It ranges from 0 to 100 %. Note: The reported speed is the intended fan speed.
      If the fan is physically blocked and unable to spin, this output will not match the actual fan speed.
      Many parts do not report fan speeds because they rely on cooling via fans in the surrounding enclosure.
    - **memory.used** - Total memory allocated by active contexts.
    - **memory.free** - Total free memory.
    - **utilization.gpu** - Percent of time over the past sample period during which one or more kernels was
      executing on the GPU. The sample period may be between 1 second and 1/6 second depending on the product.
    - **utilization.memory** - Percent of time over the past sample period during which global (device) memory was
      being read or written. The sample period may be between 1 second and 1/6 second depending on the product.
    - **temperature.gpu** - Core GPU temperature, in degrees C.
    - **temperature.memory** - HBM memory temperature, in degrees C.

    """

    def __init__(
        self,
        memory_utilization: bool = True,
        gpu_utilization: bool = True,
        intra_step_time: bool = False,
        inter_step_time: bool = False,
        fan_speed: bool = False,
        temperature: bool = False,
    ):
        """Initialize GPU metric collection settings.

        Args:
            memory_utilization: Monitor used, free, and utilization memory metrics.
            gpu_utilization: Monitor GPU utilization percentage.
            intra_step_time: Monitor elapsed time for each training batch.
            inter_step_time: Monitor elapsed time between consecutive training batches.
            fan_speed: Monitor fan speed percentage.
            temperature: Monitor GPU and memory temperatures in degrees Celsius.

        Raises:
            MisconfigurationException: NVIDIA driver is unavailable.
        """
        super().__init__()

        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            raise MisconfigurationException(
                "Cannot use NvidiaGPUStatsMonitor callback because NVIDIA driver is not installed."
            )

        self._nvidia_smi_path: str = nvidia_smi
        self._nvml: Any = None
        self._nvml_handles: list[Any] | None = None
        self._log_stats = AttributeDict(
            {
                "memory_utilization": memory_utilization,
                "gpu_utilization": gpu_utilization,
                "intra_step_time": intra_step_time,
                "inter_step_time": inter_step_time,
                "fan_speed": fan_speed,
                "temperature": temperature,
            }
        )
        self._device_ids: list[int] = []  # The logical device IDs for selected devices
        self._gpu_ids: list[str] = []  # The unmasked real GPU IDs
        self._snap_intra_step_time: float | None = None
        self._snap_inter_step_time: float | None = None
        self._batch_start_keys: list[tuple[str, str]] = self._get_gpu_stat_keys()
        self._batch_end_keys: list[tuple[str, str]] = self._batch_start_keys + self._get_gpu_device_stat_keys()
        self._batch_start_queries: list[str] = [k for k, _ in self._batch_start_keys]
        self._batch_end_queries: list[str] = [k for k, _ in self._batch_end_keys]

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str | None = None) -> None:
        """Resolve selected CUDA devices and verify callback prerequisites.

        Args:
            trainer: Lightning trainer running the callback.
            pl_module: Lightning module associated with the trainer.
            stage: Optional Lightning hook stage.

        Raises:
            MisconfigurationException: Trainer has no logger, CUDA is unavailable, or no CUDA devices are selected.
        """
        if not trainer.logger:
            raise MisconfigurationException("Cannot use GPUStatsMonitor callback with Trainer that has no logger.")

        if not CUDAAccelerator.is_available():
            raise MisconfigurationException("You are using GPUStatsMonitor but the CUDA accelerator is not available. ")

        device_ids = getattr(trainer, "device_ids", None)
        if not device_ids:
            raise MisconfigurationException("GPUStatsMonitor requires at least one CUDA device.")

        self._device_ids = sorted(set(device_ids))
        self._gpu_ids = self._get_gpu_ids(self._device_ids)
        self._init_nvml()

    def _init_nvml(self) -> None:
        """Initialize optional pynvml handles to avoid per-step nvidia-smi subprocess overhead."""
        try:
            pynvml = importlib.import_module("pynvml")

            pynvml.nvmlInit()
            handles = []
            for gpu_id in self._gpu_ids:
                if gpu_id.isdigit():
                    handles.append(pynvml.nvmlDeviceGetHandleByIndex(int(gpu_id)))
                else:
                    handles.append(pynvml.nvmlDeviceGetHandleByUUID(gpu_id))
            self._nvml = pynvml
            self._nvml_handles = handles
        except Exception:  # noqa: BLE001
            self._nvml = None
            self._nvml_handles = None

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Reset timing snapshots at the start of each training epoch.

        Args:
            trainer: Lightning trainer running the callback.
            pl_module: Lightning module associated with the trainer.
        """
        self._snap_intra_step_time: float | None = None
        self._snap_inter_step_time: float | None = None

    @rank_zero_only
    def on_train_batch_start(self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int) -> None:
        """Record the batch start time and log GPU metrics.

        Args:
            trainer: Lightning trainer running the callback.
            pl_module: Lightning module associated with the trainer.
            batch: Current training batch.
            batch_idx: Zero-based index of the current training batch.
        """
        if self._log_stats.intra_step_time:
            self._snap_intra_step_time = time.perf_counter()

        if not trainer._logger_connector.should_update_logs:
            return

        gpu_stats = self._get_gpu_stats(self._batch_start_queries)
        logs = self._parse_gpu_stats(self._device_ids, gpu_stats, self._batch_start_keys)

        if self._log_stats.inter_step_time and self._snap_inter_step_time is not None:
            # First log at beginning of second step
            logs["batch_time/inter_step (ms)"] = (time.perf_counter() - self._snap_inter_step_time) * 1000

        if trainer.logger is not None:
            trainer.logger.log_metrics(logs, step=trainer.global_step)

    @rank_zero_only
    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """Record the batch end time and log GPU metrics.

        Args:
            trainer: Lightning trainer running the callback.
            pl_module: Lightning module associated with the trainer.
            outputs: Output returned by the training step.
            batch: Current training batch.
            batch_idx: Zero-based index of the current training batch.
        """
        if self._log_stats.inter_step_time:
            self._snap_inter_step_time = time.perf_counter()

        if not trainer._logger_connector.should_update_logs:
            return

        gpu_stats = self._get_gpu_stats(self._batch_end_queries)
        logs = self._parse_gpu_stats(self._device_ids, gpu_stats, self._batch_end_keys)

        if self._log_stats.intra_step_time and self._snap_intra_step_time is not None:
            logs["batch_time/intra_step (ms)"] = (time.perf_counter() - self._snap_intra_step_time) * 1000

        if trainer.logger is not None:
            trainer.logger.log_metrics(logs, step=trainer.global_step)

    @staticmethod
    def _get_gpu_ids(device_ids: list[int]) -> list[str]:
        """Map logical CUDA device IDs to NVIDIA-visible GPU IDs.

        Args:
            device_ids: Logical CUDA device IDs selected by Lightning.

        Returns:
            NVIDIA-visible GPU IDs corresponding to the logical device IDs.

        Raises:
            ValueError: A logical device ID is outside CUDA_VISIBLE_DEVICES.
        """
        # All devices if `CUDA_VISIBLE_DEVICES` unset
        default = ",".join(str(i) for i in range(torch.cuda.device_count()))
        cuda_visible_devices = [device.strip() for device in os.getenv("CUDA_VISIBLE_DEVICES", default).split(",")]

        gpu_ids = []
        for device_id in device_ids:
            if device_id < 0 or device_id >= len(cuda_visible_devices):
                raise ValueError(f"CUDA device ID {device_id} is outside CUDA_VISIBLE_DEVICES.")
            gpu_ids.append(cuda_visible_devices[device_id])
        return gpu_ids

    def _get_gpu_stats_nvml(self, queries: list[str]) -> list[list[float]] | None:
        """Query GPU metrics directly via NVML C bindings when available."""
        nvml = self._nvml
        handles = self._nvml_handles
        if nvml is None or not handles:
            return None

        need_util = "utilization.gpu" in queries or "utilization.memory" in queries
        need_mem = "memory.used" in queries or "memory.free" in queries
        rows: list[list[float]] = []
        try:
            for handle in handles:
                util = nvml.nvmlDeviceGetUtilizationRates(handle) if need_util else None
                mem = nvml.nvmlDeviceGetMemoryInfo(handle) if need_mem else None
                row: list[float] = []
                for query in queries:
                    if query == "utilization.gpu" and util is not None:
                        row.append(float(util.gpu))
                    elif query == "utilization.memory" and util is not None:
                        row.append(float(util.memory))
                    elif query == "memory.used" and mem is not None:
                        row.append(float(mem.used) / (1024 * 1024))
                    elif query == "memory.free" and mem is not None:
                        row.append(float(mem.free) / (1024 * 1024))
                    elif query == "fan.speed":
                        row.append(float(nvml.nvmlDeviceGetFanSpeed(handle)))
                    elif query == "temperature.gpu":
                        row.append(float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)))
                    else:
                        return None
                rows.append(row)
        except Exception:  # noqa: BLE001
            return None
        return rows

    def _get_gpu_stats(self, queries: list[str]) -> list[list[float]]:
        """Query GPU metrics via NVML when available, falling back to nvidia-smi.

        Args:
            queries: nvidia-smi GPU query names to request.

        Returns:
            One numeric row per selected GPU.

        Raises:
            RuntimeError: nvidia-smi becomes unavailable after callback initialization.
            ValueError: nvidia-smi returns a non-numeric metric.
            subprocess.CalledProcessError: nvidia-smi exits with a failure status.
        """
        if not queries:
            return []

        nvml_stats = self._get_gpu_stats_nvml(queries)
        if nvml_stats is not None:
            return nvml_stats

        gpu_query = ",".join(queries)
        output_format = "csv,nounits,noheader"
        gpu_ids = ",".join(self._gpu_ids)
        nvidia_smi = self._nvidia_smi_path
        result: subprocess.CompletedProcess[str] = subprocess.run(  # noqa: S603 # nosec
            [
                nvidia_smi,
                f"--query-gpu={gpu_query}",
                f"--format={output_format}",
                f"--id={gpu_ids}",
            ],
            encoding="utf-8",
            capture_output=True,
            check=True,
        )

        stats = []
        with io.StringIO(result.stdout) as gpu_output:
            reader = csv.reader(gpu_output)
            for row in reader:
                if not row:
                    continue
                try:
                    stats.append([float(value.strip()) for value in row])
                except ValueError as error:
                    raise ValueError("nvidia-smi returned a non-numeric GPU metric.") from error
        return stats

    @staticmethod
    def _parse_gpu_stats(
        device_ids: list[int], stats: list[list[float]], keys: list[tuple[str, str]]
    ) -> dict[str, float]:
        """Convert GPU metric rows into logger metric names and values.

        Args:
            device_ids: Logical CUDA device IDs for the metric rows.
            stats: Numeric metric rows returned by nvidia-smi.
            keys: Metric names and display units in query column order.

        Returns:
            Metrics keyed by device ID, metric name, and unit.

        Raises:
            ValueError: Row or column counts do not match the requested devices and metrics.
        """
        if not keys:
            return {}
        if len(stats) != len(device_ids):
            raise ValueError("nvidia-smi returned an unexpected number of GPU rows.")

        logs = {}
        for i, device_id in enumerate(device_ids):
            if len(stats[i]) != len(keys):
                raise ValueError("nvidia-smi returned an unexpected number of GPU metric columns.")
            for j, (x, unit) in enumerate(keys):
                logs[f"device_id: {device_id}/{x} ({unit})"] = stats[i][j]
        return logs

    def _get_gpu_stat_keys(self) -> list[tuple[str, str]]:
        """Build nvidia-smi query names for batch-start metrics.

        Returns:
            Metric names and display units enabled by callback settings.
        """
        stat_keys = []

        if self._log_stats.gpu_utilization:
            stat_keys.append(("utilization.gpu", "%"))

        if self._log_stats.memory_utilization:
            stat_keys.extend([("memory.used", "MB"), ("memory.free", "MB"), ("utilization.memory", "%")])

        return stat_keys

    def _get_gpu_device_stat_keys(self) -> list[tuple[str, str]]:
        """Build nvidia-smi query names for batch-end device metrics.

        Returns:
            Metric names and display units enabled by callback settings.
        """
        stat_keys = []

        if self._log_stats.fan_speed:
            stat_keys.append(("fan.speed", "%"))

        if self._log_stats.temperature:
            stat_keys.extend([("temperature.gpu", "°C"), ("temperature.memory", "°C")])

        return stat_keys
