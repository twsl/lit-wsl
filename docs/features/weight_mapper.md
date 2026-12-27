# WeightMapper

`WeightMapper` compares a source model or state dictionary with a target `torch.nn.Module` and produces a transparent parameter mapping. It uses shapes, parameter names, module hierarchy, and optional execution order to find compatible parameters.

Use the mapping with `WeightRenamer` to rename keys in a checkpoint before loading them into the target model.

## Quick start

```python
import torch

from lit_wsl.data.weights import WeightRenamer
from lit_wsl.mapper import WeightMapper

source_state = torch.load("source.pth", map_location="cpu", weights_only=True)
target_model = TargetModel()

mapper = WeightMapper.from_state_dict(source_state, target_model)
result = mapper.suggest_mapping(threshold=0.6)

mapping = result.get_mapping()
for source_name, (target_name, score) in result.get_mapping_with_scores().items():
    print(f"{source_name} -> {target_name} ({score:.3f})")

renamer = WeightRenamer("source.pth")
renamer.rename_keys(mapping)
renamer.save("adapted.pth")
```

The default buffer mode is `exclude`. It removes non-trainable buffers before matching and focuses on parameters that will be trained.

## Constructors

### Two modules

Use this form when both source and target model instances are available:

```python
from lit_wsl.mapper import WeightMapper

mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
)
```

### State dictionary

Use this form when the original model is not available:

```python
mapper = WeightMapper.from_state_dict(
    source_state_dict=source_state,
    target_module=target_model,
)
```

The source value may be a raw state dictionary or a checkpoint containing keys such as `state_dict`, `model`, or another supported nested state dictionary. `WeightMapper` extracts the model state automatically.

### Checkpoint file

```python
mapper = WeightMapper.from_checkpoint(
    checkpoint_path="source.pth",
    target_module=target_model,
)
```

Checkpoint loading uses `weights_only=True` by default. For a trusted legacy file that contains custom Python model objects, pass `allow_unsafe_pickle=True`; full pickle loading can execute arbitrary code.

Both `from_state_dict()` and `from_checkpoint()` accept the same matching options as `WeightMapper.__init__()`.

## Matching options

### Shape tolerance

`shape_tolerance` is the relative tensor shape tolerance. The default is `0.0`, which requires exact shapes. Shape transformations such as transpose or reshape can still receive a match score when they are shape-compatible.

```python
mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    shape_tolerance=0.0,
)
```

### Execution order

Pass `dummy_input` to run a forward pass and record module execution order:

```python
import torch

mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    dummy_input=torch.randn(1, 3, 224, 224),
)
```

Execution order is optional. If it cannot be recorded, matching falls back to structural and name heuristics.

For state dictionaries, pass the dummy input alongside the target model:

```python
mapper = WeightMapper.from_state_dict(
    source_state_dict=source_state,
    target_module=target_model,
    dummy_input=torch.randn(1, 3, 224, 224),
)
```

### Incompatible components

Use incompatible component pairs to block semantically unrelated component names:

```python
mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    incompatible_pairs=[
        ({"backbone", "encoder"}, {"head", "classifier", "decoder"}),
    ],
)
```

The default is no cross-component restriction. Pass `[]` to disable restrictions explicitly.

## Buffer matching

Buffers are non-trainable tensors stored in modules. Typical examples include BatchNorm `running_mean`, `running_var`, and `num_batches_tracked`. Buffer matching matters when source and target architectures use different normalization layers, fused operations, or channel dimensions.

The mapper accepts three modes:

```python
mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    buffer_matching_mode="exclude",  # "exclude", "lenient", or "strict"
)
```

The mode can also be passed to `from_state_dict()` and `from_checkpoint()`.

### `exclude` - default

```python
mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    buffer_matching_mode="exclude",
)
```

`exclude` removes buffers before candidate generation and group matching. Use this mode when buffers will be reinitialized or recomputed during training, or when different normalization types should not affect parameter mapping.

Benefits:

- Smaller parameter search space
- Fewer buffer-only comparisons
- Lower memory and matching workload
- Trainable weight and bias matching remains the focus

### `lenient`

```python
mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    buffer_matching_mode="lenient",
)
```

`lenient` keeps statistical buffers visible and gives mismatched statistical buffers a low shape score of `0.2` instead of rejecting the match. Name, hierarchy, and other scores can still contribute. Trainable parameter shape and parameter type mismatches remain strict.

Use `lenient` when buffer similarity may help disambiguate repeated modules but should not block weight transfer.

### `strict`

```python
mapper = WeightMapper(
    source_module=source_model,
    target_module=target_model,
    buffer_matching_mode="strict",
)
```

`strict` applies the normal compatibility rules to buffers and trainable parameters. Buffer shape mismatches and missing buffer parameter types can block a group match.

Use `strict` for exact architecture matching or when preserving learned buffer values is important.

### Mode comparison

| Scenario | `strict` | `lenient` | `exclude` |
| --- | --- | --- | --- |
| Exact parameter and buffer match | Match | Match | Match |
| Buffer shape differs | Fail | Match with reduced score | Match trainable parameters |
| Weight or bias shape differs | Fail | Fail | Fail |
| Missing buffers | Fail | Depending on the surrounding match, buffer presence is not a hard block | Match trainable parameters |
| Different normalization types | Fail | May match with reduced buffer confidence | Match trainable parameters |

### Examples

#### Different buffer channel counts

A BatchNorm source has 64 channels and the target has 32 channels:

- `conv.weight` shapes match.
- `bn.running_mean` and `bn.running_var` shapes differ.
- `strict`: buffer mismatch blocks the match.
- `lenient`: trainable parameters match and mismatched statistical buffers receive low shape scores.
- `exclude`: buffers do not participate in matching.

#### Fused Conv+BN to separate Conv+BN

A source module contains `running_mean` and `running_var`, while a target fused module does not:

- `strict`: missing or incompatible buffers can block the match.
- `lenient`: the missing buffer does not hard-block trainable parameter matching.
- `exclude`: trainable parameters can match without comparing buffers.

#### BatchNorm to GroupNorm

A source BatchNorm exposes running statistics, while a target GroupNorm does not:

- `strict`: the buffer mismatch can block the match.
- `lenient`: name and hierarchy similarity may still produce a match with reduced confidence.
- `exclude`: buffers are ignored and trainable parameters remain eligible.

### What remains strict

Even in `lenient` mode:

- Trainable parameter shapes must be compatible.
- Weight parameters do not match bias parameters.
- Parameter transformations and shape tolerance still follow normal matching rules.
- Unrelated names and incompatible hierarchy positions can remain unmatched.

### Inspect buffer matches

Use result scores to review low-confidence matches:

```python
result = mapper.suggest_mapping(threshold=0.6)

for source_name, (target_name, score) in result.get_mapping_with_scores().items():
    if score < 0.7:
        print(f"Low confidence: {source_name} -> {target_name} ({score:.3f})")

for source_name, reason in result.get_unmatched().items():
    print(f"Unmatched: {source_name} ({reason})")

print("Unmatched targets:", result.unmatched_targets)
```

In `lenient` mode, buffer-related matches can have lower confidence than trainable parameter matches. Review those matches before applying the mapping.

### Switching modes

The buffer mode is fixed when the mapper instance is created. Create a new mapper instance to evaluate another mode.

Mode selection is also available on `from_state_dict()` and `from_checkpoint()`.

## Generate a mapping

```python
result = mapper.suggest_mapping(
    threshold=0.6,
    strategy="greedy",
)

mapping = result.get_mapping()
```

`suggest_mapping()` returns a `MappingResult`. Matching strategies are:

- `greedy`: fast, one-to-one selection
- `optimal`: global matching for a stronger one-to-one assignment

`threshold=None` disables threshold filtering and uses `0.0`. Typical review thresholds are `0.5` to `0.7`.

Custom scoring weights are supported:

```python
result = mapper.suggest_mapping(
    threshold=0.6,
    weights={"shape": 0.4, "name": 0.2, "hierarchy": 0.4},
)
```

The weights determine the relative contribution of tensor shape, parameter name, and module hierarchy.

## Inspect MappingResult

### Mapping and scores

```python
mapping = result.get_mapping()
mapping_with_scores = result.get_mapping_with_scores()

for source_name, (target_name, score) in mapping_with_scores.items():
    print(f"{source_name} -> {target_name}: {score:.3f}")
```

### Coverage and unmatched parameters

```python
print(f"Coverage: {result.coverage:.1%}")
print(f"Strategy: {result.strategy}")
print(f"Threshold: {result.threshold}")

for source_name, reason in result.get_unmatched().items():
    print(f"Unmatched {source_name}: {reason}")

print("Unmatched targets:", result.unmatched_targets)
```

### Low-confidence matches

```python
for match in result.get_low_confidence_matches(threshold=0.7):
    print(match.source_name, "->", match.target_name)
    print(match.score_breakdown)
```

`ParameterMatchResult` also exposes `match_type`, `transformation`, `confidence_score`, `alternative_matches`, and `transformation_code` for manual review.

### Filter a result

```python
high_confidence = result.filter_by_score(0.8)
mapping = high_confidence.get_mapping()
```

## Output validation

By default, `suggest_mapping()` tries to validate mapped weights by comparing source and target outputs. A dummy input is inferred from the source module when possible.

```python
result = mapper.suggest_mapping(
    threshold=0.6,
    validate_outputs=True,
)

if result.output_validation is not None:
    validation = result.output_validation
    print("Passed:", validation.validation_passed)
    print("Cosine similarity:", validation.output_cosine_sim)
```

Disable validation for state-dictionary-only workflows or when forward execution is expensive:

```python
result = mapper.suggest_mapping(validate_outputs=False)
```

Validation requires source and target modules. It is skipped or reported as an error when a valid forward pass cannot be performed.

## Apply a mapping

```python
from lit_wsl.data.weights import WeightRenamer

mapping = result.get_mapping()

renamer = WeightRenamer("source.pth")
renamer.rename_keys(mapping)
renamer.save("adapted.pth")

state = torch.load("adapted.pth", map_location="cpu", weights_only=True)
target_model.load_state_dict(state, strict=False)
```

Review unmatched parameters before using `strict=False`. Some names may need a manual mapping or may belong to a newly initialized part of the target architecture.

## Analysis and reports

Print a text summary:

```python
mapper.print_analysis(top_n=20, show_unmatched=True)
```

Export a machine-readable report:

```python
mapper.export_mapping_report("mapping_report.json")
```

Generate an executable transformation script:

```python
script = result.generate_transformation_script()
print(script)
```

## Review workflow

1. Create the mapper from modules or a checkpoint.
2. Choose `exclude`, `lenient`, or `strict` buffer handling.
3. Generate matches with an initial threshold of `0.6`.
4. Inspect low-confidence matches and unmatched target names.
5. Adjust threshold, weights, incompatible components, or dummy input if needed.
6. Apply or export the reviewed mapping.
7. Load the adapted state dictionary and run a model-level smoke test.

## Limitations

- Exact shape matching is required unless a recognized shape transformation is possible.
- The mapper does not merge or split parameter tensors.
- Completely unrelated parameter names can reduce confidence even when shapes match.
- Output validation depends on a forward pass being valid for the supplied or inferred input.
- Structural and name heuristics cannot prove semantic equivalence.

## Related workflows

- [Weight Mapping CLI](weight_mapping_cli.md) for terminal inspection and reports.
- [Weight Renamer](weight_renamer.md) for applying a reviewed mapping.

## Source

[WeightMapper source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/mapper/weight_mapper.py)
