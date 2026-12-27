"""Lightning callback orchestration for generic pretraining sources."""

from collections.abc import Mapping, Sequence
from types import MethodType
from typing import Any, cast

from lightning import Callback, LightningDataModule
from lightning.pytorch import LightningModule, Trainer
import torch
from torch import Tensor, nn

from lit_wsl.callbacks.pretraining.head_manager import HeadManager
from lit_wsl.callbacks.pretraining.pretraining_head import PretrainingHead
from lit_wsl.callbacks.pretraining.pretraining_source import PretrainingSource
from lit_wsl.callbacks.pretraining.runtime import run_shared_step
from lit_wsl.callbacks.pretraining.schedule import active_source_index, total_pretraining_epochs


class PretrainingCallback(Callback):
    """Train replacement heads from custom model modules and data modules.

    The callback temporarily replaces named model heads while an active source
    data module is used. Replacement heads and frozen target parameters are
    restored when a source changes or pretraining completes.

    Args:
        sources: Ordered custom pretraining sources.

    Raises:
        TypeError: If sources or source entries have invalid types.
        ValueError: If sources are empty or have duplicate names.
    """

    def __init__(self, sources: Sequence[PretrainingSource]) -> None:
        """Initialize callback state and validate the source schedule.

        Args:
            sources: Ordered custom pretraining sources.

        Raises:
            TypeError: If sources or source entries have invalid types.
            ValueError: If sources are empty or have duplicate names.
        """
        super().__init__()
        if isinstance(sources, (str, bytes)):
            raise TypeError("sources must be a sequence")
        if not sources:
            raise ValueError("sources must contain at least one PretrainingSource")
        if not all(isinstance(source, PretrainingSource) for source in sources):
            raise TypeError("sources entries must be PretrainingSource instances")

        names = [source.name for source in sources]
        if len(names) != len(set(names)):
            raise ValueError("source names must be unique")

        head_targets: list[tuple[str, str]] = []
        for source in sources:
            for head in source.heads:
                owner = (source.name, head.replacement_target)
                if owner in head_targets:
                    raise ValueError(
                        f"source {source.name!r} assigns multiple heads to replacement target {head.replacement_target!r}"
                    )
                head_targets.append(owner)

        self.sources = tuple(sources)
        self.total_pretraining_epochs = total_pretraining_epochs(self.sources)

        self.original_datamodule: LightningDataModule | None = None
        self.active_source_index = 0
        self.in_pretraining = True

        self.head_manager = HeadManager()
        self._replacement_records = self.head_manager.replacement_records
        self._head_optimizers = self.head_manager.head_optimizers
        self._initialized_head_names = self.head_manager.initialized_head_names
        self._inferred_features = self.head_manager.inferred_features

        self._original_training_step: Any = None
        self._original_validation_step: Any = None
        self._original_automatic_optimization: bool | None = None
        self._methods_patched = False

    @property
    def active_source(self) -> PretrainingSource:
        """Return the source active for the current epoch.

        Returns:
            Active pretraining source.
        """
        return self.sources[self.active_source_index]

    def state_dict(self) -> dict[str, Any]:
        """Save callback phase state.

        Returns:
            Serializable pretraining phase and inferred feature state.
        """
        return {
            "in_pretraining": self.in_pretraining,
            "active_source_index": self.active_source_index,
            "inferred_features": dict(self._inferred_features),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore callback phase state.

        Args:
            state_dict: Serialized callback phase and inferred feature state.
        """
        in_pretraining = state_dict["in_pretraining"]
        if not isinstance(in_pretraining, bool):
            raise TypeError("in_pretraining must be a boolean")
        self.in_pretraining = in_pretraining

        restored_source_index = state_dict["active_source_index"]
        if (
            isinstance(restored_source_index, bool)
            or not isinstance(restored_source_index, int)
            or not 0 <= restored_source_index < len(self.sources)
        ):
            raise ValueError("active_source_index must refer to a configured source")
        self.active_source_index = restored_source_index

        inferred_features = state_dict["inferred_features"]
        if not isinstance(inferred_features, dict) or not all(
            isinstance(key, str) and isinstance(value, int) and value > 0 for key, value in inferred_features.items()
        ):
            raise ValueError("inferred_features must map strings to positive integers")
        self.head_manager.inferred_features = dict(inferred_features)
        self._inferred_features = self.head_manager.inferred_features

    def _model_root(self, pl_module: LightningModule) -> nn.Module:
        """Get the module root used for dotted target resolution."""
        root = getattr(pl_module, "model", pl_module)
        if not isinstance(root, nn.Module):
            raise TypeError("Lightning module model must be a torch.nn.Module")
        return root

    def _restore_heads(self) -> None:
        """Restore replacement heads and previously frozen parameters."""
        self.head_manager.restore()

    def shared_step(
        self,
        pl_module: LightningModule,
        batch: Any,
    ) -> tuple[list[Tensor], list[Tensor], list[tuple[str, Tensor | Mapping[str, Tensor]]]]:
        """Run all replacement heads for one pretraining batch.

        Args:
            pl_module: Lightning module containing target modules and heads.
            batch: Source batch before adaptation.

        Returns:
            Losses, logits, and optional named metrics.

        Raises:
            AttributeError: If configured modules cannot be resolved.
            TypeError: If batch, head, loss, or metric output types are invalid.
            ValueError: If a replacement head has no trainable parameters.
        """
        return run_shared_step(
            self._model_root(pl_module),
            pl_module.device,
            self.active_source,
            batch,
            self.head_manager,
        )

    def _training_step(
        self,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> Mapping[str, Tensor]:
        """Run and optimize pretraining heads for one training batch.

        Args:
            pl_module: Lightning module receiving the batch.
            batch: Source training batch.
            batch_idx: Lightning batch index.

        Returns:
            Logged loss and metric values.
        """
        del batch_idx
        losses, _logits, metrics = self.shared_step(pl_module, batch)
        result: dict[str, Tensor] = {}

        source = self.active_source
        for head, loss in zip(source.heads, losses, strict=True):
            key = self.head_manager.unique_head_key(source, head)
            loss.backward()
            optimizer = self.head_manager.head_optimizers[key]
            optimizer.step()
            optimizer.zero_grad()

            metric_name = f"pretraining/{source.name}/{head.name}/loss"
            pl_module.log(metric_name, loss.detach(), on_step=True, on_epoch=True)
            result[metric_name] = loss.detach()

        for head_name, metric in metrics:
            if isinstance(metric, Mapping):
                for name, value in metric.items():
                    if isinstance(value, Tensor) and value.numel() == 1:
                        log_name = f"pretraining/{source.name}/{head_name}/{name}"
                        pl_module.log(log_name, value.detach(), on_step=True, on_epoch=True)
                        result[log_name] = value.detach()
            elif metric.numel() == 1:
                log_name = f"pretraining/{source.name}/{head_name}/metric"
                pl_module.log(log_name, metric.detach(), on_step=True, on_epoch=True)
                result[log_name] = metric.detach()

        return result

    def _validation_step(
        self,
        pl_module: LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Mapping[str, Tensor]:
        """Evaluate pretraining heads for one validation batch.

        Args:
            pl_module: Lightning module receiving the batch.
            batch: Source validation batch.
            batch_idx: Lightning batch index.
            dataloader_idx: Lightning validation dataloader index.

        Returns:
            Logged loss and metric values.
        """
        del batch_idx, dataloader_idx
        losses, _logits, metrics = self.shared_step(pl_module, batch)
        result: dict[str, Tensor] = {}
        source = self.active_source

        for head, loss in zip(source.heads, losses, strict=True):
            log_name = f"pretraining/{source.name}/{head.name}/loss"
            pl_module.log(log_name, loss.detach(), on_step=False, on_epoch=True, sync_dist=True)
            result[log_name] = loss.detach()

        for head_name, metric in metrics:
            if isinstance(metric, Mapping):
                for name, value in metric.items():
                    if isinstance(value, Tensor) and value.numel() == 1:
                        log_name = f"pretraining/{source.name}/{head_name}/{name}"
                        pl_module.log(log_name, value.detach(), on_step=False, on_epoch=True, sync_dist=True)
                        result[log_name] = value.detach()
            elif metric.numel() == 1:
                log_name = f"pretraining/{source.name}/{head_name}/metric"
                pl_module.log(log_name, metric.detach(), on_step=False, on_epoch=True, sync_dist=True)
                result[log_name] = metric.detach()

        return result

    def _patch_model(self, pl_module: LightningModule) -> None:
        """Temporarily route Lightning steps through pretraining steps."""
        if self._methods_patched:
            return
        self._original_training_step = pl_module.training_step
        self._original_validation_step = pl_module.validation_step
        self._original_automatic_optimization = getattr(pl_module, "automatic_optimization", True)

        pl_module.training_step = MethodType(self._training_step, pl_module)
        pl_module.validation_step = MethodType(self._validation_step, pl_module)
        pl_module.automatic_optimization = False
        self._methods_patched = True

    def _restore_model(self, pl_module: LightningModule) -> None:
        """Restore the Lightning module's original step methods."""
        if not self._methods_patched:
            return
        if self._original_training_step is not None:
            pl_module.training_step = self._original_training_step
        if self._original_validation_step is not None:
            pl_module.validation_step = self._original_validation_step
        if self._original_automatic_optimization is not None:
            pl_module.automatic_optimization = self._original_automatic_optimization
        self._methods_patched = False

    def _switch_datamodule(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        datamodule: LightningDataModule,
    ) -> None:
        """Activate a data module on the trainer and all loop data sources."""
        dynamic_trainer = cast(Any, trainer)
        data_connector = getattr(dynamic_trainer, "_data_connector", None)
        attach_datamodule = getattr(data_connector, "attach_datamodule", None)
        if callable(attach_datamodule):
            attach_datamodule(pl_module, datamodule=datamodule)
        else:
            dynamic_trainer.datamodule = datamodule

    @staticmethod
    def _reload_dataloaders(trainer: Trainer, pl_module: LightningModule) -> None:
        """Rebuild train and validation loaders after a datamodule transition."""
        dynamic_trainer = cast(Any, trainer)
        fit_loop = getattr(dynamic_trainer, "fit_loop", None)
        if fit_loop is None:
            reset_train = getattr(dynamic_trainer, "reset_train_dataloader", None)
            reset_val = getattr(dynamic_trainer, "reset_val_dataloader", None)
            if callable(reset_train):
                reset_train(pl_module)
            if callable(reset_val):
                reset_val(pl_module)
            return

        fit_loop._combined_loader = None
        fit_loop.setup_data()
        val_loop = fit_loop.epoch_loop.val_loop
        val_loop._combined_loader = None
        val_loop.setup_data()

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Preserve the original data module and activate the first source.

        Args:
            trainer: Lightning trainer managing the fit run.
            pl_module: Lightning module receiving pretraining hooks.
            stage: Lightning stage name.

        Raises:
            TypeError: If the fit was configured with explicit dataloaders instead of a datamodule.
        """
        if stage != "fit":
            return

        original_datamodule = getattr(trainer, "datamodule", None)
        if not isinstance(original_datamodule, LightningDataModule):
            raise TypeError(
                "PretrainingCallback requires a LightningDataModule passed to Trainer.fit; "
                "explicit train_dataloaders and val_dataloaders cannot be restored safely"
            )

        if self.original_datamodule is None:
            self.original_datamodule = original_datamodule
        self.active_source_index = 0
        self.in_pretraining = True
        self._switch_datamodule(trainer, pl_module, self.active_source.datamodule)
        source = self.active_source
        source.datamodule.setup(stage)
        self._patch_model(pl_module)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Ensure the Lightning module uses pretraining step methods."""
        del trainer
        self._patch_model(pl_module)

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Switch sources or restore normal training at an epoch boundary."""
        if not self.in_pretraining:
            return

        epoch = trainer.current_epoch
        if epoch >= self.total_pretraining_epochs:
            self.in_pretraining = False
            self._restore_heads()
            self._restore_model(pl_module)
            if self.original_datamodule is not None:
                self._switch_datamodule(trainer, pl_module, self.original_datamodule)
                self._reload_dataloaders(trainer, pl_module)
            return

        next_source_index = active_source_index(self.sources, epoch)
        if next_source_index != self.active_source_index:
            self._restore_heads()
            self.active_source_index = next_source_index
            self._switch_datamodule(trainer, pl_module, self.active_source.datamodule)
            self.active_source.datamodule.setup("fit")
            self._reload_dataloaders(trainer, pl_module)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Restore heads and step methods after fitting."""
        del trainer
        self._restore_heads()
        self._restore_model(pl_module)
