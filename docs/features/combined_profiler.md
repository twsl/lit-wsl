# Combined Profiler

`CombinedProfiler` combines Lightning's PyTorch operator profiling with Python line profiling. It supports standard Lightning actions and custom actions, Chrome or TensorBoard traces, rank-aware reports, and Lightning metric logging.

## Basic configuration

```python
from lightning.pytorch import Trainer
from lit_wsl.training.profilers import CombinedProfiler

profiler = CombinedProfiler(
    functions_to_profile=[MyLightningModule.training_step],
    export_to_chrome=True,
    row_limit=20,
    sort_by_key="cpu_time_total",
    print_summary=True,
    print_line_stats=True,
)

trainer = Trainer(profiler=profiler)
trainer.fit(model)
```

Pass one or more normal functions, bound methods, decorated functions, partial callables, or classes to `functions_to_profile`. Decorated functions are unwrapped by default. Set `unwrap_decorated=False` to register wrappers exactly as passed.

## Custom actions

Use the profiler's inherited Lightning context for custom actions during a Trainer run:

```python
profiler = CombinedProfiler(functions_to_profile=[process_batch])

with profiler.profile("process_batch"):
    process_batch(batch)
```

`profile()` preserves Lightning's lifecycle and yields the action name. Lightning finalizes the complete profiler run when the Trainer finishes.

## Standalone actions

Use `torch_profile()` outside a Trainer-managed run when direct access to the active PyTorch profiler is required:

```python
profiler = CombinedProfiler(functions_to_profile=[process_batch])

with profiler.torch_profile("process_batch") as torch_profiler:
    process_batch(batch)
    torch_profiler.step()
```

`torch_profile()` stops and finalizes profiling on every exit path. On normal exit, it prints the configured operator and line summaries. Exceptions stop and finalize profiling before the original exception propagates. The raw profiler is no longer active after the context exits.

Do not use `torch_profile()` for custom actions during an active Trainer-managed profiler run because its immediate finalization would split that run. Use `profile()` for Trainer actions instead.

## Operator profiling

The following options map directly to Lightning and PyTorch profiling:

- `activities`, `schedule`, `on_trace_ready`
- `record_shapes`, `profile_memory`, `with_stack`, `with_flops`, `with_modules`
- `experimental_config`, `group_by_input_shapes`, `emit_nvtx`, `export_to_chrome`
- `dirpath`, `filename`, `row_limit`, `sort_by_key`, `record_module_names`, `table_kwargs`

Additional PyTorch profiler keyword arguments are forwarded through `**profiler_kwargs`.

## Line profiling

```python
profiler = CombinedProfiler(
    functions_to_profile=[model.training_step, dataloader_worker],
    line_output_unit=1e-6,
    stripzeros=False,
    line_details=True,
    line_summarize=False,
    line_sort=True,
    top_line_limit=20,
    dump_line_stats=True,
    line_stats_filename="line_stats",
)
```

Use `get_expensive_lines(limit=10)` for structured line records:

```python
for line in profiler.get_expensive_lines(10):
    print(line.filename, line.line_number, line.function)
    print(line.hits, line.seconds, line.percent)
```

`dump_line_stats=True` writes native line-profiler `.lprof` files into the configured `dirpath`. Distributed runs receive rank-specific filenames.

## Metrics

Set `log_metrics=True` to send action durations and expensive-line summaries to the active Lightning logger. The default prefix is `profiler`:

```text
profiler/<stage>/<action>/duration_seconds
profiler/<stage>/<action>/mean_duration_seconds
profiler/<stage>/<action>/total_duration_seconds
profiler/<stage>/line_1/seconds
profiler/<stage>/line_1/percent
```

Only rank zero sends metrics. Set `log_metrics=False` to disable logger writes.

## Distributed and CUDA traces

Pass a Lightning `filename` and `dirpath` to generate rank-specific report names. `PyTorchProfiler` schedule and trace behavior remains available for distributed training.

For CUDA graphs, capture annotations separately with PyTorch's `mark_kernels` or `mark_stream` APIs. Pass their mapping to a custom `on_trace_ready` callback while the captured graph remains alive. CombinedProfiler does not capture CUDA graphs itself.
