"""LoRA fine-tuning callback for architecture-agnostic model adaptation.

Low-Rank Adaptation injects trainable matrices into selected convolutional,
linear, embedding, and attention modules while freezing the base weights.
Module selection combines regular-expression name matching with a type
allow-list and integrates with Lightning's callback lifecycle.

References:
    Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021.
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
import re
from typing import Any

from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks.finetuning import BackboneFinetuning, BaseFinetuning, multiplicative
import torch
from torch import nn
from torch.nn.modules.utils import _pair, _single

from lit_wsl.modules.lora.attention import LoRAMultiheadAttention
from lit_wsl.modules.lora.conv import LoRAConv1d, LoRAConv2d
from lit_wsl.modules.lora.conv_transpose import LoRAConvTranspose2d
from lit_wsl.modules.lora.embedding import LoRAEmbedding
from lit_wsl.modules.lora.linear import LoRALinear
from lit_wsl.modules.lora.wrapper import LoRA
from lit_wsl.utils.logger import get_logger

_SUPPED_CLASSES = [
    nn.Conv1d,
    nn.Conv2d,
    nn.ConvTranspose2d,
    nn.Linear,
    nn.Embedding,
    nn.MultiheadAttention,
]
# Module type → human-readable name used in ``target_module_types``.
_SUPPORTED_TYPES: dict[str, type] = {c.__name__: c for c in _SUPPED_CLASSES}


@dataclass
class LoRASettings:
    """Configure LoRA adapter injection and checkpoint behavior.

    Args:
        rank: Rank of each low-rank decomposition. Higher ranks add capacity
            and trainable parameters.
        alpha: Scaling factor for LoRA updates. A common default is twice
            the rank.
        dropout: Dropout probability applied after LoRA projection.
        target_modules: Regular-expression patterns matched against fully
            qualified module names.
        target_module_types: Names of module types eligible for adaptation.
            Supported names are ``Conv1d``, ``Conv2d``, ``ConvTranspose2d``,
            ``Linear``, ``Embedding``, and ``MultiheadAttention``.
        include_attention: Add ``Linear`` and ``MultiheadAttention`` to
            ``target_module_types``.
        gradient_checkpointing: Enable gradient checkpointing when the model
            exposes ``gradient_checkpointing_enable``.
        freeze_base: Freeze base-model parameters before adapter injection.
        save_adapter_only: Store only adapter state and LoRA settings in
            Lightning checkpoints.
    """

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["conv"])
    target_module_types: list[str] = field(default_factory=lambda: ["Conv2d"])
    include_attention: bool = False
    gradient_checkpointing: bool = False
    freeze_base: bool = True
    save_adapter_only: bool = False

    def __post_init__(self) -> None:
        """Validate settings and add supported attention target types."""
        if not isinstance(self.rank, int) or isinstance(self.rank, bool) or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be a finite non-negative number")
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout must be between 0 and 1")

        if not self.target_modules:
            raise ValueError("target_modules must contain at least one regular expression")
        for pattern in self.target_modules:
            if not isinstance(pattern, str) or not pattern:
                raise ValueError("target_modules entries must be non-empty strings")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid target_modules regular expression: {pattern!r}") from exc

        if self.include_attention:
            for typ in ("Linear", "MultiheadAttention"):
                if typ not in self.target_module_types:
                    self.target_module_types.append(typ)

        unsupported = [typ for typ in self.target_module_types if typ not in _SUPPORTED_TYPES]
        if unsupported:
            raise ValueError(f"unsupported target_module_types: {unsupported}")


class LoRAFinetuning(BackboneFinetuning):
    """Apply LoRA adapters through Lightning fine-tuning hooks.

    Supported target types are ``nn.Conv1d``, ``nn.Conv2d``,
    ``nn.ConvTranspose2d``, ``nn.Linear``, ``nn.Embedding``, and
    ``nn.MultiheadAttention``. Adapter injection preserves the model hierarchy
    and replaces matched modules with LoRA wrappers.

    Args:
        settings: LoRA configuration. Uses default settings when omitted.
        unfreeze_backbone_at_epoch: Epoch at which to start backbone
            unfreezing.
        lambda_func: Function that schedules backbone learning-rate updates.
        backbone_initial_ratio_lr: Ratio used to derive the backbone learning
            rate.
        backbone_initial_lr: Initial backbone learning rate.
        should_align: Align backbone learning rate with the base learning rate
            when the backbone rate exceeds it.
        initial_denom_lr: Denominator used for the initial unfrozen learning
            rate.
        train_bn: Keep BatchNorm parameters trainable during fine-tuning.
        verbose: Print backbone learning-rate updates.
        rounding: Decimal precision used when printing learning rates.
    """

    def __init__(
        self,
        settings: LoRASettings | None = None,
        unfreeze_backbone_at_epoch: int = 0,
        lambda_func: Callable[..., float] = multiplicative,
        backbone_initial_ratio_lr: float = 10e-2,
        backbone_initial_lr: float | None = None,
        should_align: bool = True,
        initial_denom_lr: float = 10.0,
        train_bn: bool = True,
        verbose: bool = False,
        rounding: int = 12,
    ) -> None:
        super().__init__(
            unfreeze_backbone_at_epoch=unfreeze_backbone_at_epoch,
            lambda_func=lambda_func,
            backbone_initial_ratio_lr=backbone_initial_ratio_lr,
            backbone_initial_lr=backbone_initial_lr,
            should_align=should_align,
            initial_denom_lr=initial_denom_lr,
            train_bn=train_bn,
            verbose=verbose,
            rounding=rounding,
        )
        self.settings = settings or LoRASettings()
        self._original_modules: dict[str, nn.Module] = {}
        self._lora_applied = False
        self.logger = get_logger(__name__)

        # Build the set of nn.Module types to target.
        self._target_types: tuple[type, ...] = tuple(
            _SUPPORTED_TYPES[t] for t in self.settings.target_module_types if t in _SUPPORTED_TYPES
        )

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Freeze base parameters and inject LoRA adapters for fitting.

        Args:
            trainer: Lightning trainer managing the fit run.
            pl_module: Lightning module containing the target model.
            stage: Current Lightning stage.
        """
        if stage != "fit" or self._lora_applied:
            return
        self.freeze_before_training(pl_module)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Initialize base fine-tuning state without requiring a backbone.

        Args:
            trainer: Lightning trainer managing the fit run.
            pl_module: Lightning module containing the target model.
        """
        BaseFinetuning.on_fit_start(self, trainer, pl_module)

    def freeze_before_training(self, pl_module: LightningModule) -> None:
        """Prepare the model for LoRA fine-tuning.

        Optionally enables gradient checkpointing, freezes base parameters,
        injects adapters, and logs parameter counts.

        Args:
            pl_module: Lightning module containing the target model.
        """
        if self._lora_applied:
            return

        model: Any = getattr(pl_module, "model", pl_module)

        # Enable gradient checkpointing if requested
        if self.settings.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            enable_gradient_checkpointing = model.gradient_checkpointing_enable
            enable_gradient_checkpointing()

        # Freeze all base parameters first
        if self.settings.freeze_base:
            for param in model.parameters():
                param.requires_grad = False

        num_adapted = 0
        root_is_target = (
            self._matches_type(model) and self._matches_target("") and self._min_features(model) >= self.settings.rank
        )
        if isinstance(model, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            root_is_target = root_is_target and (model.groups == 1 or self.settings.rank % model.groups == 0)

        if root_is_target:
            root_wrapper = self._create_lora_wrapper(model)
            if hasattr(pl_module, "model"):
                pl_module.model = root_wrapper
            model = root_wrapper
            num_adapted = 1
        else:
            num_adapted = self._inject_lora(model)
        self._lora_applied = True

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ratio = trainable_params / total_params * 100 if total_params > 0 else 0

        self.logger.info(
            "LoRA applied to %d modules | Total params: %s | Trainable: %s (%.1f%%)",
            num_adapted,
            f"{total_params:,}",
            f"{trainable_params:,}",
            ratio,
        )

    def finetune_function(self, pl_module: LightningModule, epoch: int, optimizer: torch.optim.Optimizer) -> None:
        """Leave LoRA parameters unchanged across epochs.

        Override this method to add custom epoch-based adapter or backbone
        unfreezing behavior.

        Args:
            pl_module: Lightning module containing the target model.
            epoch: Current training epoch.
            optimizer: Optimizer used by the training run.
        """

    def _matches_target(self, module_name: str) -> bool:
        """Check whether a module name matches an adapter target pattern.

        Args:
            module_name: Fully qualified module name.

        Returns:
            Whether at least one target pattern matches.
        """
        return any(re.search(pattern, module_name) for pattern in self.settings.target_modules)

    def _matches_type(self, module: nn.Module) -> bool:
        """Check whether a module type is allowed for adapter injection.

        Args:
            module: Module to inspect.

        Returns:
            Whether the module type belongs to the configured allow-list.
        """
        return isinstance(module, self._target_types)

    @staticmethod
    def _min_features(module: nn.Module) -> int:
        """Return the smallest relevant dimension for a supported module.

        Args:
            module: Module whose input and output dimensions should be checked.

        Returns:
            Minimum input or output dimension, or zero for unsupported types.
        """
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            return min(module.in_channels, module.out_channels)
        if isinstance(module, nn.ConvTranspose2d):
            return min(module.in_channels, module.out_channels)
        if isinstance(module, nn.Linear):
            return min(module.in_features, module.out_features)
        if isinstance(module, nn.Embedding):
            return min(module.num_embeddings, module.embedding_dim)
        if isinstance(module, nn.MultiheadAttention):
            return module.embed_dim
        return 0

    def _create_lora_wrapper(self, module: nn.Module) -> nn.Module:
        """Create the adapter wrapper for a supported base module.

        Args:
            module: Base module to adapt.

        Returns:
            LoRA wrapper containing the base module and trainable adapter.

        Raises:
            TypeError: If module type is not supported.
        """
        rank = self.settings.rank
        alpha = self.settings.alpha
        dropout = self.settings.dropout

        if isinstance(module, nn.Conv2d):
            kernel_size = _pair(module.kernel_size)
            stride = _pair(module.stride)
            padding = module.padding if isinstance(module.padding, str) else _pair(module.padding)
            dilation = _pair(module.dilation)
            lora_mod = LoRAConv2d(
                in_channels=module.in_channels,
                out_channels=module.out_channels,
                rank=rank,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                padding_mode=module.padding_mode,
                groups=module.groups,
                bias=False,
                dropout=dropout,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
            return LoRA(module, lora_mod, alpha=alpha, rank=rank, freeze_base=self.settings.freeze_base)

        if isinstance(module, nn.Conv1d):
            kernel_size = _single(module.kernel_size)
            stride = _single(module.stride)
            padding = module.padding if isinstance(module.padding, str) else _single(module.padding)
            dilation = _single(module.dilation)
            lora_mod = LoRAConv1d(
                in_channels=module.in_channels,
                out_channels=module.out_channels,
                rank=rank,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                padding_mode=module.padding_mode,
                groups=module.groups,
                bias=False,
                dropout=dropout,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
            return LoRA(module, lora_mod, alpha=alpha, rank=rank, freeze_base=self.settings.freeze_base)

        if isinstance(module, nn.ConvTranspose2d):
            kernel_size = _pair(module.kernel_size)
            stride = _pair(module.stride)
            padding = _pair(module.padding)
            output_padding = _pair(module.output_padding)
            dilation = _pair(module.dilation)
            lora_mod = LoRAConvTranspose2d(
                in_channels=module.in_channels,
                out_channels=module.out_channels,
                rank=rank,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                dilation=dilation,
                padding_mode=module.padding_mode,
                groups=module.groups,
                bias=False,
                dropout=dropout,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
            return LoRA(module, lora_mod, alpha=alpha, rank=rank, freeze_base=self.settings.freeze_base)

        if isinstance(module, nn.Linear):
            lora_mod = LoRALinear(
                in_features=module.in_features,
                out_features=module.out_features,
                rank=rank,
                dropout=dropout,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
            return LoRA(module, lora_mod, alpha=alpha, rank=rank, freeze_base=self.settings.freeze_base)

        if isinstance(module, nn.Embedding):
            lora_mod = LoRAEmbedding(
                num_embeddings=module.num_embeddings,
                embedding_dim=module.embedding_dim,
                rank=rank,
                sparse=module.sparse,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
            return LoRA(module, lora_mod, alpha=alpha, rank=rank, freeze_base=self.settings.freeze_base)

        if isinstance(module, nn.MultiheadAttention):
            weight = module.in_proj_weight if module.in_proj_weight is not None else module.out_proj.weight
            lora_mod = LoRAMultiheadAttention(
                embed_dim=module.embed_dim,
                num_heads=module.num_heads,
                rank=rank,
                bias=False,
                kdim=module.kdim,
                vdim=module.vdim,
                device=weight.device,
                dtype=weight.dtype,
            )
            return LoRA(module, lora_mod, alpha=alpha, rank=rank, freeze_base=self.settings.freeze_base)

        # Should not reach here if _matches_type is correct.
        raise TypeError(f"Unsupported module type for LoRA: {type(module)}")

    def _inject_lora(self, model: nn.Module) -> int:
        """Replace matching modules with LoRA wrappers.

        Modules smaller than the configured rank are left unchanged.

        Args:
            model: Model to modify in place.

        Returns:
            Number of modules replaced with adapters.
        """
        if isinstance(model, LoRA):
            return 0

        modules_to_replace: list[tuple[str, nn.Module, str]] = []

        for name, module in model.named_modules():
            if not name:
                continue
            if any(name.startswith(f"{selected_name}.") for selected_name, _parent, _attr in modules_to_replace):
                continue
            if not self._matches_type(module):
                continue
            if not self._matches_target(name):
                continue
            # Skip very small modules and incompatible grouped convolution ranks.
            if self._min_features(module) < self.settings.rank:
                continue
            if (
                isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d))
                and module.groups > 1
                and self.settings.rank % module.groups != 0
            ):
                continue

            # Find the parent module and attribute name
            parts = name.rsplit(".", 1)
            if len(parts) == 2:
                parent_name, attr_name = parts
                parent = model.get_submodule(parent_name)
            else:
                attr_name = parts[0]
                parent = model

            modules_to_replace.append((name, parent, attr_name))

        num_adapted = 0
        for name, parent, attr_name in modules_to_replace:
            original = getattr(parent, attr_name)
            self._original_modules[name] = original

            lora_wrapper = self._create_lora_wrapper(original)
            setattr(parent, attr_name, lora_wrapper)
            num_adapted += 1

        return num_adapted

    def on_save_checkpoint(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        """Filter checkpoint state when adapter-only saving is enabled.

        Args:
            trainer: Lightning trainer saving the checkpoint.
            pl_module: Lightning module associated with the checkpoint.
            checkpoint: Checkpoint dictionary to update in place.
        """
        if not self.settings.save_adapter_only:
            return

        state_dict = checkpoint.get("state_dict", {})
        lora_state: OrderedDict[str, Any] = OrderedDict()
        for key, value in state_dict.items():
            if "lora_module" in key.split("."):
                lora_state[key] = value

        checkpoint["state_dict"] = lora_state
        checkpoint["lora_settings"] = {
            "rank": self.settings.rank,
            "alpha": self.settings.alpha,
            "dropout": self.settings.dropout,
            "target_modules": self.settings.target_modules,
            "target_module_types": self.settings.target_module_types,
            "include_attention": self.settings.include_attention,
            "freeze_base": self.settings.freeze_base,
            "gradient_checkpointing": self.settings.gradient_checkpointing,
            "save_adapter_only": self.settings.save_adapter_only,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return callback state for checkpointing.

        Returns:
            Callback state containing LoRA application and configuration values.
        """
        state = super().state_dict()
        state.update(
            {
                "lora_applied": self._lora_applied,
                "lora_rank": self.settings.rank,
                "lora_alpha": self.settings.alpha,
                "lora_dropout": self.settings.dropout,
                "lora_target_modules": self.settings.target_modules,
                "lora_target_module_types": self.settings.target_module_types,
                "lora_include_attention": self.settings.include_attention,
                "lora_freeze_base": self.settings.freeze_base,
                "lora_gradient_checkpointing": self.settings.gradient_checkpointing,
                "lora_save_adapter_only": self.settings.save_adapter_only,
            }
        )
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore callback state from a checkpoint.

        Adds missing backbone-finetuning keys for compatibility with legacy
        LoRA-only callback state.

        Args:
            state_dict: Previously saved callback state.
        """
        self._lora_applied = False
        self.settings.rank = state_dict.get("lora_rank", self.settings.rank)
        self.settings.alpha = state_dict.get("lora_alpha", self.settings.alpha)
        self.settings.dropout = state_dict.get("lora_dropout", self.settings.dropout)
        self.settings.target_modules = state_dict.get("lora_target_modules", self.settings.target_modules)
        if "lora_target_module_types" in state_dict:
            self.settings.target_module_types = state_dict["lora_target_module_types"]
        if "lora_include_attention" in state_dict:
            self.settings.include_attention = state_dict["lora_include_attention"]
        if "lora_freeze_base" in state_dict:
            self.settings.freeze_base = state_dict["lora_freeze_base"]
        if "lora_gradient_checkpointing" in state_dict:
            self.settings.gradient_checkpointing = state_dict["lora_gradient_checkpointing"]
        if "lora_save_adapter_only" in state_dict:
            self.settings.save_adapter_only = state_dict["lora_save_adapter_only"]
        self._target_types = tuple(
            _SUPPORTED_TYPES[t] for t in self.settings.target_module_types if t in _SUPPORTED_TYPES
        )
        # Ensure parent keys exist for backward compatibility with
        # checkpoints saved before the BackboneFinetuning refactor.
        if "previous_backbone_lr" not in state_dict:
            state_dict["previous_backbone_lr"] = None
        if "internal_optimizer_metadata" not in state_dict:
            state_dict["internal_optimizer_metadata"] = {}
        super().load_state_dict(state_dict)
