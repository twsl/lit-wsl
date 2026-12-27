"""Temporary replacement-head and target-module lifecycle."""

from typing import Any

import torch
from torch import Tensor, nn

from lit_wsl.callbacks.pretraining.module_resolver import resolve_module, resolve_parent
from lit_wsl.callbacks.pretraining.pretraining_head import PretrainingHead
from lit_wsl.callbacks.pretraining.pretraining_source import PretrainingSource
from lit_wsl.callbacks.pretraining.representation import extract_representation, set_pretraining


class HeadManager:
    """Own temporary heads, optimizers, inferred widths, and target freezes."""

    def __init__(self) -> None:
        """Initialize empty replacement state."""
        self.replacement_records: dict[str, tuple[nn.Module, str, str, nn.Module]] = {}
        self.head_optimizers: dict[str, torch.optim.Optimizer] = {}
        self.initialized_head_names: set[str] = set()
        self.inferred_features: dict[str, int] = {}
        self.target_parameter_states: dict[int, tuple[nn.Parameter, bool]] = {}
        self.frozen_target_paths: set[str] = set()

    def unique_head_key(self, source: PretrainingSource, head: PretrainingHead) -> str:
        """Build the stable state key for a source head.

        Args:
            source: Pretraining source that owns the head.
            head: Replacement head configuration.

        Returns:
            Source-and-head key.
        """
        return f"{source.name}:{head.name}"

    def forward_representation(
        self,
        root: nn.Module,
        head: PretrainingHead,
        module_input: Any,
    ) -> Tensor:
        """Run a target module and extract its flattened representation.

        Args:
            root: Root model module.
            head: Head configuration controlling target mode and extraction.
            module_input: Data adapted for the target module.

        Returns:
            Flattened tensor representation.

        Raises:
            AttributeError: If the target module cannot be resolved.
            TypeError: If target output or extracted representation is invalid.
        """
        target = resolve_module(root, head.target_module)
        if head.freeze_target:
            with torch.no_grad(), set_pretraining(target, False):
                output = target(module_input)
        else:
            with set_pretraining(target, True):
                output = target(module_input)

        representation = (
            head.representation_fn(output) if head.representation_fn is not None else extract_representation(output)
        )
        if not isinstance(representation, Tensor):
            raise TypeError("representation_fn must return a torch.Tensor")
        return representation.flatten(start_dim=1)

    def initialize_head(
        self,
        source: PretrainingSource,
        head: PretrainingHead,
        root: nn.Module,
        device: torch.device,
        representation: Tensor,
    ) -> None:
        """Infer width and replace a model module with a temporary head.

        Args:
            source: Source currently owning the replacement head.
            head: Replacement-head configuration.
            root: Root model module.
            device: Device used for the replacement head.
            representation: Sample representation for width inference.

        Raises:
            AttributeError: If replacement target resolution fails.
            TypeError: If model or target types are invalid.
            ValueError: If replacement or target configuration is invalid.
        """
        key = self.unique_head_key(source, head)
        if key in self.initialized_head_names:
            return

        in_features = head.in_features
        if in_features is None:
            in_features = self.inferred_features.get(key)
        if in_features is None:
            in_features = int(representation.flatten(start_dim=1).shape[1])
            self.inferred_features[key] = in_features

        replacement = head.head_factory(in_features, device).to(device)
        parent, child_name = resolve_parent(root, head.replacement_target)
        original = getattr(parent, child_name)

        setattr(parent, child_name, replacement)
        self.replacement_records[key] = (parent, child_name, head.replacement_target, original)
        self.initialized_head_names.add(key)

        if head.freeze_target and head.target_module not in self.frozen_target_paths:
            target = resolve_module(root, head.target_module)
            for parameter in target.parameters():
                state_key = id(parameter)
                self.target_parameter_states[state_key] = (parameter, parameter.requires_grad)
                parameter.requires_grad = False
            self.frozen_target_paths.add(head.target_module)

        trainable_parameters = [parameter for parameter in replacement.parameters() if parameter.requires_grad]
        if not trainable_parameters:
            raise ValueError(f"replacement head {head.name!r} has no trainable parameters")
        self.head_optimizers[key] = torch.optim.AdamW(trainable_parameters, lr=head.learning_rate)

    def restore(self) -> None:
        """Restore replacement heads and previously frozen parameters."""
        for _key, (parent, child_name, _path, original) in self.replacement_records.items():
            setattr(parent, child_name, original)
        self.replacement_records.clear()
        self.head_optimizers.clear()
        self.initialized_head_names.clear()
        for parameter, requires_grad in self.target_parameter_states.values():
            parameter.requires_grad = requires_grad
        self.target_parameter_states.clear()
        self.frozen_target_paths.clear()
