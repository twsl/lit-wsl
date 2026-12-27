import copy
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import nn

from lit_wsl.utils.checkpoint import extract_state_dict, load_checkpoint_as_dict


class WeightRenamer:
    """Utility class for renaming keys in PyTorch weight files.

    This class provides functionality to load PyTorch checkpoint files,
    rename keys according to a mapping dictionary, and save the modified
    weights back to disk.

    Example:
        >>> from lit_wsl.data.weights import WeightRenamer
        >>>
        >>> # Load weights with weights-only torch.load (default)
        >>> renamer = WeightRenamer("model.pth")
        >>>
        >>> # Or normalize a checkpoint through the compatibility loader
        >>> renamer = WeightRenamer("model.pth", use_checkpoint_loader=True)
        >>>
        >>> # Full pickle loading requires explicit trusted-file opt-in
        >>> renamer = WeightRenamer("model.pth", allow_unsafe_pickle=True)
        >>>
        >>> # List all keys
        >>> renamer.print_summary()
        >>>
        >>> # Search for specific keys
        >>> matching = renamer.search_keys("backbone")
        >>>
        >>> # Rename specific keys
        >>> renamer.rename_keys({
        >>>     "backbone.conv1": "backbone.layer1.conv",
        >>>     "head.fc": "head.classifier"
        >>> })
        >>>
        >>> # Replace a prefix
        >>> renamer.rename_with_prefix("model.", "backbone.")
        >>>
        >>> # Remove a prefix
        >>> renamer.remove_prefix("module.")
        >>>
        >>> # Save modified weights
        >>> renamer.save("renamed_model.pth")
    """

    def __init__(
        self,
        weight_path: str | Path,
        use_checkpoint_loader: bool = False,
        *,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        """Initialize the WeightRenamer with a weight file.

        Args:
            weight_path: Path to the PyTorch weight file (.pth, .pt, or .ckpt).
            use_checkpoint_loader: Normalize supported checkpoint wrappers as dictionaries.
            allow_unsafe_pickle: Permit full pickle loading for a trusted legacy checkpoint.
        """
        self.weight_path = Path(weight_path)
        if not self.weight_path.exists():
            raise FileNotFoundError(f"Weight file not found: {weight_path}")

        if use_checkpoint_loader or allow_unsafe_pickle:
            self.weights = load_checkpoint_as_dict(
                self.weight_path,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        else:
            loaded = torch.load(self.weight_path, map_location="cpu", weights_only=True)  # nosec B614
            if isinstance(loaded, nn.Module):
                self.weights = {
                    "__class__": f"{loaded.__class__.__module__}.{loaded.__class__.__name__}",
                    "state_dict": loaded.state_dict(),
                }
            else:
                self.weights = loaded
        self._original_weights = None

    def _find_state_dict_container(self) -> dict[str, Any]:
        """Find the dictionary that owns the checkpoint parameters."""
        if isinstance(self.weights, dict):
            state_dict = self.weights.get("state_dict")
            if isinstance(state_dict, dict):
                return state_dict

            if "model" in self.weights:
                model = self.weights["model"]
                if isinstance(model, dict):
                    if isinstance(model.get("state_dict"), dict):
                        return model["state_dict"]
                    values = list(model.values())
                    if values and all(hasattr(value, "shape") for value in values):
                        return model

            values = list(self.weights.values())
            if values and all(hasattr(value, "shape") for value in values):
                return self.weights

        if isinstance(self.weights, nn.Module):
            return self.weights.state_dict()

        try:
            return extract_state_dict(self.weights)
        except ValueError as error:
            raise TypeError("Unsupported weight file format.") from error

    @property
    def state_dict(self) -> dict[str, Any]:
        """Get the state dict from the loaded weights.

        Returns:
            The state dictionary containing model parameters
        """
        return self._find_state_dict_container()

    def _replace_state_dict(self, new_state_dict: dict[str, Any]) -> None:
        """Replace parameters while preserving checkpoint metadata."""
        if isinstance(self.weights, nn.Module):
            self.weights.load_state_dict(new_state_dict)
            return

        if isinstance(self.weights, dict):
            if isinstance(self.weights.get("state_dict"), dict):
                self.weights["state_dict"] = new_state_dict
                return

            if "model" in self.weights:
                model = self.weights["model"]
                if isinstance(model, dict):
                    if isinstance(model.get("state_dict"), dict):
                        model["state_dict"] = new_state_dict
                    else:
                        values = list(model.values())
                        if values and all(hasattr(value, "shape") for value in values):
                            self.weights["model"] = new_state_dict
                        else:
                            model["state_dict"] = new_state_dict
                else:
                    self.weights["model"] = new_state_dict
                return

            values = list(self.weights.values())
            if values and all(hasattr(value, "shape") for value in values):
                self.weights.clear()
                self.weights.update(new_state_dict)
                return

            extracted = extract_state_dict(self.weights)
            if extracted is self.weights:
                self.weights.clear()
                self.weights.update(new_state_dict)
            else:
                self.weights["state_dict"] = new_state_dict
            return

        raise TypeError("Unsupported weight file format.")

    def list_keys(self) -> list[str]:
        """List all keys in the state dict.

        Returns:
            List of all parameter keys
        """
        return list(self.state_dict.keys())

    def search_keys(self, pattern: str) -> list[str]:
        """Search for keys matching a pattern.

        Args:
            pattern: String pattern to search for (case-insensitive)

        Returns:
            List of keys containing the pattern
        """
        pattern_lower = pattern.lower()
        return [key for key in self.list_keys() if pattern_lower in key.lower()]

    def rename_keys(
        self,
        key_mapping: dict[str, str],
        preserve_unmapped: bool = True,
        backup: bool = True,
        *,
        strict: bool = True,
    ) -> None:
        """Rename keys in the state dict according to a mapping.

        Args:
            key_mapping: Dictionary mapping old key names to new key names
            preserve_unmapped: Whether to keep keys not in the mapping
            backup: Whether to backup the original weights before renaming
            strict: Whether every mapped source key must exist in the checkpoint
        """
        state_dict = self.state_dict

        if not isinstance(key_mapping, dict):
            raise TypeError("key_mapping must be a dictionary")

        missing_keys = [key for key in key_mapping if key not in state_dict]
        if strict and missing_keys:
            raise KeyError(f"Keys not found in checkpoint: {missing_keys}")

        invalid_targets = [target for target in key_mapping.values() if not isinstance(target, str) or not target]
        if invalid_targets:
            raise ValueError("Renamed keys must be non-empty strings")

        target_sources: dict[str, list[str]] = {}
        for source, target in key_mapping.items():
            if source not in state_dict:
                continue
            target_sources.setdefault(target, []).append(source)

        duplicate_targets = {target: sources for target, sources in target_sources.items() if len(sources) > 1}
        if duplicate_targets:
            raise ValueError(f"Multiple keys map to the same target: {duplicate_targets}")

        collisions = [target for target in target_sources if target in state_dict and target not in key_mapping]
        if collisions:
            raise ValueError(f"Renamed keys would overwrite existing keys: {collisions}")

        if backup and self._original_weights is None:
            self._original_weights = copy.deepcopy(self.weights)

        new_state_dict = {}
        for old_key, value in state_dict.items():
            if old_key in key_mapping:
                new_key = key_mapping[old_key]
                new_state_dict[new_key] = value
            elif preserve_unmapped:
                new_state_dict[old_key] = value

        self._replace_state_dict(new_state_dict)

    def rename_with_prefix(
        self,
        old_prefix: str,
        new_prefix: str,
        backup: bool = True,
    ) -> None:
        """Rename all keys by replacing a prefix.

        Args:
            old_prefix: Prefix to replace
            new_prefix: New prefix to use
            backup: Whether to backup the original weights before renaming
        """
        if backup and self._original_weights is None:
            self._original_weights = copy.deepcopy(self.weights)

        state_dict = self.state_dict
        key_mapping = {}

        for key in state_dict:
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix) :]
                key_mapping[key] = new_key

        if key_mapping:
            self.rename_keys(key_mapping, preserve_unmapped=True, backup=False)
        else:
            print(f"No keys found with prefix: {old_prefix}")

    def remove_prefix(self, prefix: str, backup: bool = True) -> None:
        """Remove a prefix from all matching keys.

        Args:
            prefix: Prefix to remove
            backup: Whether to backup the original weights before renaming
        """
        self.rename_with_prefix(prefix, "", backup=backup)

    def add_prefix(self, prefix: str, backup: bool = True) -> None:
        """Add a prefix to all keys.

        Args:
            prefix: Prefix to add
            backup: Whether to backup the original weights before renaming
        """
        if backup and self._original_weights is None:
            self._original_weights = copy.deepcopy(self.weights)

        state_dict = self.state_dict
        key_mapping = {key: f"{prefix}{key}" for key in state_dict}
        self.rename_keys(key_mapping, preserve_unmapped=False, backup=False)

    def restore_backup(self) -> None:
        """Restore the original weights from backup."""
        if self._original_weights is None:
            raise ValueError("No backup available. Enable backup when renaming.")
        self.weights = copy.deepcopy(self._original_weights)
        print("Restored original weights from backup")

    def save(self, output_path: str | Path) -> None:
        """Save the modified weights to a file.

        Args:
            output_path: Path where the modified weights should be saved
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)

        try:
            torch.save(self.weights, temporary_path)
            temporary_path.replace(output_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

        print(f"Saved modified weights to: {output_path}")

    def print_summary(self) -> None:
        """Print a summary of the loaded weights."""
        state_dict = self.state_dict
        print(f"Weight file: {self.weight_path}")
        print(f"Total parameters: {len(state_dict)}")
        print(f"Total elements: {sum(v.numel() for v in state_dict.values() if hasattr(v, 'numel'))}")
        print("\nFirst 10 keys:")
        for key in list(state_dict.keys())[:10]:
            shape = state_dict[key].shape if hasattr(state_dict[key], "shape") else "N/A"
            print(f"  {key}: {shape}")
        if len(state_dict) > 10:
            print(f"  ... and {len(state_dict) - 10} more")


def rename_checkpoint_keys(
    input_path: str | Path,
    output_path: str | Path,
    key_mapping: dict[str, str] | None = None,
    old_prefix: str | None = None,
    new_prefix: str | None = None,
    use_checkpoint_loader: bool = False,
) -> None:
    """Convenience function to rename keys in a checkpoint file.

    Args:
        input_path: Path to the input checkpoint file
        output_path: Path to save the modified checkpoint
        key_mapping: Dictionary mapping old key names to new key names
        old_prefix: Prefix to replace (used with new_prefix)
        new_prefix: New prefix to use (used with old_prefix)
        use_checkpoint_loader: Whether to enable robust loading for model objects and custom classes
    """
    if new_prefix is not None and old_prefix is None:
        raise ValueError("new_prefix requires old_prefix")
    if key_mapping is not None and not isinstance(key_mapping, dict):
        raise TypeError("key_mapping must be a dictionary")

    renamer = WeightRenamer(input_path, use_checkpoint_loader=use_checkpoint_loader)

    if key_mapping:
        renamer.rename_keys(key_mapping)

    if old_prefix is not None and new_prefix is not None:
        renamer.rename_with_prefix(old_prefix, new_prefix, backup=False)
    elif old_prefix is not None:
        renamer.remove_prefix(old_prefix, backup=False)

    renamer.save(output_path)
