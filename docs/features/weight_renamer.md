# WeightRenamer

`WeightRenamer` loads PyTorch checkpoints, renames state dictionary keys, and saves adapted checkpoint files while preserving supported metadata.

## Rename checkpoint keys

```python
from lit_wsl.models.weight_renamer import WeightRenamer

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

## Loading model objects

Use the checkpoint loader when the source file contains a model object or nested custom checkpoint structure:

```python
renamer = WeightRenamer(
    "old_model.ckpt",
    use_checkpoint_loader=True,
)
```

The default loader uses `torch.load(..., weights_only=True)` for standard state dictionaries and checkpoints.

## Workflow with WeightMapper

```python
from lit_wsl.mapper import WeightMapper
from lit_wsl.models.weight_renamer import WeightRenamer

mapper = WeightMapper.from_checkpoint("old_model.pth", target_model)
result = mapper.suggest_mapping(threshold=0.6)

renamer = WeightRenamer("old_model.pth")
renamer.rename_keys(result.get_mapping())
renamer.save("adapted_model.pth")
```

Review unmatched parameters before loading adapted weights with strict state loading disabled.

## Source

[WeightRenamer source](../../src/lit_wsl/models/weight_renamer.py)
