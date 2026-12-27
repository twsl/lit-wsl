# Weight Mapping CLI

`lit-wsl` is a command-line interface for inspecting source checkpoint hierarchies and visualizing suggested mappings into a target PyTorch model. It is useful for quick mapping diagnosis before applying a rename in Python.

!!! warning "Checkpoint security"
    The CLI loads only tensor-safe checkpoint data with `weights_only=True`.

## Prepare a target model

The target model must be importable and constructible with no arguments:

```python
# target_model.py
from torch import nn


class Target(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 2)
```

Pass it as `module.path:ClassName`, for example `target_model:Target` when the file is on Python's import path.

## Visualize suggested mappings

```bash
lit-wsl visualize-mapping \
    source.pt \
    target_model:Target \
    --threshold 0.6 \
    --max-matches 30
```

`visualize-mapping`:

1. Loads `source.pt`.
2. Constructs the target class with no arguments.
3. Compares source state keys with target parameters.
4. Prints scored matches and unmatched entries.

Use `--output report.html` to save a Rich HTML report or `--format text` for text output. Use `-v` to print a traceback after a mapping error.

## Visualize model hierarchy

```bash
lit-wsl visualize-hierarchy \
    source.pt \
    --model target_model:Target \
    --side both \
    --max-depth 4
```

The command shows source, target, or both module trees. Parameter shapes are enabled by default. An HTML or text report can be selected with `--output` and `--format`.

The current implementation constructs a target model for every hierarchy invocation, so `--model` is required even when `--side source` is selected. When `--side both --output` is used, only the target hierarchy is saved. Use `--no-show-shapes` to hide shape columns.

## Analyze mappings

```bash
lit-wsl analyze-mapping \
    source.pt \
    target_model:Target \
    --threshold 0.6 \
    --show-hierarchy
```

`analyze-mapping` prints source and target hierarchies, scored mapping results, and optional matched hierarchies. `--max-depth`, `--max-matches`, and `--max-unmatched` limit output size.

## Version

```bash
lit-wsl --version
lit-wsl version
```

Both forms print the installed package version.

## Apply a mapping

The CLI visualizes results but does not write adapted checkpoint weights. Apply a selected mapping with Python:

```python
from lit_wsl.data.weights import WeightRenamer
from lit_wsl.mapper import WeightMapper

mapper = WeightMapper.from_checkpoint("source.pt", target_model)
result = mapper.suggest_mapping(threshold=0.6)

renamer = WeightRenamer("source.pt")
renamer.rename_keys(result.mapping)
renamer.save("adapted.pt")
```

Review `result.unmatched` and low scores before applying the mapping or disabling strict loading.

## Command limitations

- The target class must be imported from Python and construct with no required arguments.
- `--show-unmatched`, `--show-hierarchy`, and `--show-shapes` default to enabled; use their `--no-*` forms to disable them.
- Checkpoint structure, model constructor errors, import failures, and mapping errors return exit code 1 with an error message.

## Related APIs

- [Weight Mapper](weight_mapper.md)
- [Weight Renamer](weight_renamer.md)
