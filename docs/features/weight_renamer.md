# WeightRenamer

`WeightRenamer` loads PyTorch checkpoints, renames state dictionary keys, and saves adapted checkpoint files while preserving supported metadata.

## Rename checkpoint keys

```python
from lit_wsl.data.weights import WeightRenamer

renamer = WeightRenamer("old_model.pth")
renamer.rename_keys(
    {
        "backbone.conv1": "backbone.layer1.conv",
        "head.fc": "head.classifier",
    }
)
renamer.save("adapted_model.pth")
```

## Remove or replace prefixes

```python
renamer = WeightRenamer("old_model.pth")

renamer.remove_prefix("module.")
renamer.rename_with_prefix("model.", "backbone.")
renamer.save("adapted_model.pth")
```

Use `rename_keys()` for explicit mappings, `remove_prefix()` for a shared prefix, and `rename_with_prefix()` to replace one prefix with another.

## Inspect keys

```python
renamer = WeightRenamer("old_model.pth")

renamer.print_summary()

backbone_keys = renamer.search_keys("backbone")
print(backbone_keys)

state_dict = renamer.state_dict
print(state_dict.keys())
```

## Loading nested checkpoints and model objects

Use the checkpoint loader to normalize nested checkpoint wrappers:

```python
renamer = WeightRenamer(
    "old_model.ckpt",
    use_checkpoint_loader=True,
)
```

Loading remains tensor-only and uses `torch.load(..., weights_only=True)`. A legacy checkpoint containing a full custom model object requires explicit trusted-file opt-in:

```python
renamer = WeightRenamer(
    "old_model.ckpt",
    use_checkpoint_loader=True,
    allow_unsafe_pickle=True,
)
```

Full pickle loading can execute arbitrary code. Use it only with a file whose source is trusted.

## Workflow with WeightMapper

```python
from lit_wsl.data.weights import WeightRenamer
from lit_wsl.mapper import WeightMapper

mapper = WeightMapper.from_checkpoint("old_model.pth", target_model)
result = mapper.suggest_mapping(threshold=0.6)

renamer = WeightRenamer("old_model.pth")
renamer.rename_keys(result.get_mapping())
renamer.save("adapted_model.pth")
```

Review unmatched parameters before loading adapted weights with strict state loading disabled.

## Related workflows

- [Weight Mapper](weight_mapper.md) suggests names and shapes to rename.
- [Weight Mapping CLI](weight_mapping_cli.md) visualizes mapping candidates.

## Source

[WeightRenamer source](https://github.com/twsl/lit-wsl/blob/main/src/lit_wsl/data/weights/renamer.py)
