from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import time
from typing import Any
import warnings

from lightning.pytorch.profilers import PyTorchProfiler
from lightning.pytorch.utilities import rank_zero_only
from line_profiler import LineProfiler
import torch
from torch.autograd import ProfilerActivity

from lit_wsl.utils.callable import resolve_actual_function

ExperimentalConfigType = object | None


def is_decorated(func: Callable[..., Any]) -> bool:
    """Return whether a callable resolves to a different underlying function."""
    return resolve_actual_function(func) is not func


def unwrap_function(func: Callable[..., Any]) -> Callable[..., Any]:
    """Resolve a decorated or TorchDynamo-wrapped function."""
    return resolve_actual_function(func)


@dataclass(frozen=True)
class LineProfileRecord:
    """Aggregated timing for one Python source line."""

    function: str
    filename: str
    line_number: int
    hits: int
    seconds: float
    seconds_per_hit: float
    percent: float


class CombinedProfiler(PyTorchProfiler):
    """Combine Lightning PyTorch profiling with line-by-line Python profiling."""

    def __init__(
        self,
        functions_to_profile: Sequence[Callable[..., Any] | object] | Callable[..., Any] | object | None = None,
        dirpath: Path | str | None = None,
        filename: str | None = None,
        activities: list[ProfilerActivity] | None = None,
        schedule: Callable[..., Any] | None = None,
        on_trace_ready: Callable[..., Any] | None = None,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        with_modules: bool = False,
        experimental_config: ExperimentalConfigType = None,
        group_by_input_shapes: bool = False,
        emit_nvtx: bool = False,
        export_to_chrome: bool = True,
        row_limit: int = 10,
        sort_by_key: str | None = "cpu_time_total",
        record_module_names: bool = True,
        table_kwargs: dict[str, Any] | None = None,
        print_summary: bool = True,
        print_line_stats: bool = True,
        line_details: bool = True,
        line_summarize: bool = False,
        line_sort: bool = False,
        line_rich: bool = False,
        line_config: str | Path | bool | None = None,
        output_unit: float = 1e-6,
        line_output_unit: float | None = None,
        stripzeros: bool = False,
        unwrap_decorated: bool = True,
        top_line_limit: int = 10,
        dump_line_stats: bool = False,
        line_stats_filename: str = "line_stats",
        log_metrics: bool = True,
        metric_prefix: str = "profiler",
        output_dir: Path | str | None = None,
        schedule_instance: Callable[..., Any] | None = None,
        summary_sort_by: str | None = None,
        summary_row_limit: int | None = None,
        **profiler_kwargs: Any,
    ):
        """Initialize combined operator and line profiling.

        Args:
            functions_to_profile: Callables to profile line by line. None profiles no Python lines.
            dirpath: Directory for summaries and traces.
            filename: Base filename for profiler reports and rank-specific reports.
            activities: PyTorch profiler activities. CPU is automatic; CUDA is added when available.
            schedule: PyTorch profiler schedule controlling wait, warmup, active, and repeat phases.
            on_trace_ready: Optional PyTorch trace callback.
            record_shapes: Whether to record tensor shapes.
            profile_memory: Whether to record memory usage.
            with_stack: Whether to record Python/C++ call stacks.
            with_flops: Whether to estimate FLOPs.
            with_modules: Whether to record module hierarchy.
            experimental_config: Optional PyTorch experimental profiler configuration.
            group_by_input_shapes: Whether to group operator calls by input shapes.
            emit_nvtx: Whether to emit NVTX ranges for visualization tools.
            export_to_chrome: Whether to export Chrome traces.
            row_limit: Maximum operator summary rows.
            sort_by_key: Operator table sort key.
            record_module_names: Whether to record Lightning module names.
            table_kwargs: Additional arguments passed to the operator summary table.
            print_summary: Whether to include the PyTorch operator summary.
            print_line_stats: Whether to include native line-profiler output.
            line_details: Show detailed per-line line-profiler statistics.
            line_summarize: Show summarized function statistics.
            line_sort: Sort detailed line-profiler output.
            line_rich: Use rich line-profiler rendering when available.
            line_config: Optional line-profiler configuration path or boolean config mode.
            output_unit: Timing unit in seconds for legacy-compatible line output.
            line_output_unit: Explicit timing unit in seconds for line output.
            stripzeros: Hide lines with zero hits.
            unwrap_decorated: Resolve decorators and TorchDynamo wrappers before registration.
            top_line_limit: Maximum expensive source lines appended to the summary.
            dump_line_stats: Write native line-profiler statistics at teardown.
            line_stats_filename: Base filename for dumped line-profiler statistics.
            log_metrics: Log action durations and summary metrics to the Lightning logger.
            metric_prefix: Prefix for logged profiler metrics.
            output_dir: Deprecated alias for dirpath.
            schedule_instance: Deprecated alias for schedule.
            summary_sort_by: Deprecated alias for sort_by_key.
            summary_row_limit: Deprecated alias for row_limit.
            **profiler_kwargs: Additional arguments passed to torch.profiler.profile.
        """
        if schedule_instance is not None:
            if schedule is not None:
                raise ValueError("Provide either schedule or schedule_instance, not both")
            warnings.warn("schedule_instance is deprecated; use schedule", DeprecationWarning, stacklevel=2)
            schedule = schedule_instance

        if output_dir is not None:
            if dirpath is not None:
                raise ValueError("Provide either dirpath or output_dir, not both")
            warnings.warn("output_dir is deprecated; use dirpath", DeprecationWarning, stacklevel=2)
            dirpath = output_dir

        if summary_sort_by is not None:
            warnings.warn("summary_sort_by is deprecated; use sort_by_key", DeprecationWarning, stacklevel=2)
            sort_by_key = summary_sort_by

        if summary_row_limit is not None:
            warnings.warn("summary_row_limit is deprecated; use row_limit", DeprecationWarning, stacklevel=2)
            row_limit = summary_row_limit

        if line_output_unit is not None:
            output_unit = line_output_unit

        if activities is None:
            activities = [ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)

        profiler_args: dict[str, Any] = {
            "activities": activities,
            "schedule": schedule,
            "on_trace_ready": on_trace_ready,
            "record_shapes": record_shapes,
            "profile_memory": profile_memory,
            "with_stack": with_stack,
            "with_flops": with_flops,
            "with_modules": with_modules,
        }
        if experimental_config is not None:
            profiler_args["experimental_config"] = experimental_config
        profiler_args.update(profiler_kwargs)

        super().__init__(
            dirpath=dirpath,
            filename=filename,
            group_by_input_shapes=group_by_input_shapes,
            emit_nvtx=emit_nvtx,
            export_to_chrome=export_to_chrome,
            row_limit=row_limit,
            sort_by_key=sort_by_key,
            record_module_names=record_module_names,
            table_kwargs=table_kwargs,
            **profiler_args,
        )

        self.logger = logging.getLogger(__name__)
        self.output_unit = output_unit
        self.stripzeros = stripzeros
        self.unwrap_decorated = unwrap_decorated
        self.print_summary = print_summary
        self.print_line_stats = print_line_stats
        self.line_details = line_details
        self.line_summarize = line_summarize
        self.line_sort = line_sort
        self.line_rich = line_rich
        self.line_config = line_config
        self.top_line_limit = top_line_limit
        self.dump_line_stats = dump_line_stats
        self.line_stats_filename = line_stats_filename
        self.log_metrics = log_metrics
        self.metric_prefix = metric_prefix.strip("/") or "profiler"
        self.functions_to_profile = self._normalize_targets(functions_to_profile)
        self.line_profiler = self._initialize_line_profiler()
        self._active_actions: dict[str, float] = {}
        self._recorded_durations: dict[str, list[float]] = {}
        self._stage: str | None = None

    def _normalize_targets(
        self,
        functions_to_profile: Sequence[Callable[..., Any] | object] | Callable[..., Any] | object | None,
    ) -> list[object]:
        if functions_to_profile is None:
            return []
        if callable(functions_to_profile):
            return [functions_to_profile]
        if isinstance(functions_to_profile, Sequence) and not isinstance(functions_to_profile, str):
            return list(functions_to_profile)
        return [functions_to_profile]

    def _initialize_line_profiler(self) -> LineProfiler:
        """Register all requested line-profiling targets."""
        line_profiler = LineProfiler()
        for func in self.functions_to_profile:
            target = unwrap_function(func) if self.unwrap_decorated and callable(func) else func
            try:
                if callable(target):
                    line_profiler.add_callable(target)
                else:
                    line_profiler.add_callable(target)
            except (AttributeError, TypeError, ValueError) as error:
                self.logger.warning("Could not register line-profiling target %r: %s", target, error)
            if target is not func:
                self.logger.debug("Unwrapped function: %s", getattr(target, "__name__", target))
        return line_profiler

    def setup(self, stage: str, local_rank: int | None = None, log_dir: str | None = None) -> None:
        """Initialize Lightning and reset run-specific profiling state."""
        super().setup(stage=stage, local_rank=local_rank, log_dir=log_dir)
        self._stage = stage
        self._active_actions = {}
        self._recorded_durations = {}
        self.line_profiler = self._initialize_line_profiler()

    @rank_zero_only
    def _log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        trainer = getattr(getattr(self, "_lightning_module", None), "trainer", None)
        if trainer is None:
            return
        logger = getattr(trainer, "logger", None)
        if logger is None:
            return
        if step is None:
            step = getattr(trainer, "global_step", None)
        logger.log_metrics(metrics, step=step)

    @staticmethod
    def _sanitize_metric_label(label: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_.-]+", "_", label).strip("_") or "action"

    def start(self, action_name: str) -> None:
        """Start PyTorch and line profiling for one Lightning action."""
        if action_name in self._active_actions:
            raise ValueError(f"Attempted to start an already active action: {action_name}")

        super().start(action_name)
        self._active_actions[action_name] = time.perf_counter()
        if self.functions_to_profile:
            self.line_profiler.enable_by_count()

    def stop(self, action_name: str) -> None:
        """Stop one action and record wall time and line-profiler results."""
        if action_name not in self._active_actions:
            raise ValueError(f"Attempted to stop an action that was never started: {action_name}")

        started = self._active_actions.pop(action_name)
        duration = time.perf_counter() - started
        self._recorded_durations.setdefault(action_name, []).append(duration)

        if self.functions_to_profile:
            try:
                self.line_profiler.disable_by_count()
            except Exception:
                self.logger.exception("Failed to disable line profiling for %s", action_name)

        try:
            super().stop(action_name)
        except Exception:
            self.logger.exception("Failed to stop PyTorch profiler action %s", action_name)
            raise

        if self.log_metrics:
            action = self._sanitize_metric_label(action_name)
            stage = self._sanitize_metric_label(self._stage or "run")
            self._log_metrics({f"{self.metric_prefix}/{stage}/{action}/duration_seconds": duration})

    @contextmanager
    def torch_profile(self, action_name: str = "torch_profile") -> Generator[Any, None, None]:
        """Profile a standalone action and yield the active PyTorch profiler."""
        self.start(action_name)
        completed = False
        summary = ""
        cleanup_error: Exception | None = None
        try:
            yield self.profiler
            completed = True
        finally:
            try:
                self.stop(action_name)
            except Exception as error:
                cleanup_error = error
                self.logger.exception("Failed to stop standalone profiler action %s", action_name)
            try:
                summary = self.summary()
            except Exception as error:
                if cleanup_error is None:
                    cleanup_error = error
                self.logger.exception("Failed to finalize standalone profiler action %s", action_name)

            if completed:
                if cleanup_error is not None:
                    raise cleanup_error
                if summary:
                    print(summary)

    def get_expensive_lines(self, limit: int = 10) -> list[LineProfileRecord]:
        """Return source lines ranked by accumulated total seconds."""
        if not self.functions_to_profile:
            return []

        stats = self.line_profiler.get_stats()
        by_line: dict[tuple[str, str, int], list[Any]] = {}
        for (filename, _start_line, function), timings in stats.timings.items():
            for line_number, hits, ticks in timings:
                key = (str(filename), str(function), int(line_number))
                record = by_line.setdefault(key, [0, 0.0])
                record[0] += int(hits)
                record[1] += int(ticks) * stats.unit

        total_seconds = sum(record[1] for record in by_line.values())
        records = [
            LineProfileRecord(
                function=function,
                filename=filename,
                line_number=line_number,
                hits=record[0],
                seconds=record[1],
                seconds_per_hit=record[1] / record[0] if record[0] else 0.0,
                percent=(record[1] / total_seconds * 100.0) if total_seconds else 0.0,
            )
            for (filename, function, line_number), record in by_line.items()
        ]
        records.sort(key=lambda record: (-record.seconds, record.filename, record.line_number))
        if limit >= 0:
            return records[:limit]
        return records

    def _build_line_summary(self) -> str:
        if not self.print_line_stats or not self.functions_to_profile:
            return ""

        import io

        stream = io.StringIO()
        self.line_profiler.print_stats(
            stream=stream,
            output_unit=self.output_unit,
            stripzeros=self.stripzeros,
            details=self.line_details,
            summarize=self.line_summarize,
            sort=self.line_sort,
            rich=self.line_rich,
            config=self.line_config,
        )
        expensive_lines = self.get_expensive_lines(self.top_line_limit)
        if expensive_lines:
            stream.write("\nExpensive source lines:\n")
            for record in expensive_lines:
                stream.write(
                    f"{record.filename}:{record.line_number} {record.function} "
                    f"hits={record.hits} time={record.seconds:.6f}s "
                    f"per_hit={record.seconds_per_hit:.9f}s ({record.percent:.2f}%)\n"
                )
        return stream.getvalue()

    def _log_summary_metrics(self) -> None:
        if not self.log_metrics:
            return

        stage = self._sanitize_metric_label(self._stage or "run")
        metrics: dict[str, float] = {}
        for action_name, durations in self._recorded_durations.items():
            action = self._sanitize_metric_label(action_name)
            total = sum(durations)
            metrics[f"{self.metric_prefix}/{stage}/{action}/mean_duration_seconds"] = total / len(durations)
            metrics[f"{self.metric_prefix}/{stage}/{action}/total_duration_seconds"] = total

        for index, record in enumerate(self.get_expensive_lines(self.top_line_limit), start=1):
            metrics[f"{self.metric_prefix}/{stage}/line_{index}/seconds"] = record.seconds
            metrics[f"{self.metric_prefix}/{stage}/line_{index}/percent"] = record.percent

        if metrics:
            self._log_metrics(metrics)

    def summary(self) -> str:
        """Return PyTorch, line-profiler, and expensive-line summaries."""
        pytorch_summary = super().summary() if self.print_summary else ""
        if not self.print_summary:
            super().summary()

        line_summary = self._build_line_summary()
        summaries = [summary for summary in (pytorch_summary, line_summary) if summary]
        self._log_summary_metrics()
        return "\n".join(summaries)

    def teardown(self, stage: str | None = None) -> None:
        """Write optional native line stats and clean up inherited profiler state."""
        if self.functions_to_profile:
            while self._active_actions:
                action_name = next(iter(self._active_actions))
                self.stop(action_name)

        if self.dump_line_stats and self.functions_to_profile:
            rank = getattr(self, "_local_rank", None)
            rank_suffix = f"-rank-{rank}" if rank is not None else ""
            dirpath = getattr(self, "dirpath", None)
            output_dir = Path(dirpath) if dirpath is not None else Path()
            output_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{self.line_stats_filename}{rank_suffix}.lprof"
            self.line_profiler.dump_stats(output_dir / filename)

        super().teardown(stage=stage)
