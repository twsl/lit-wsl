from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Generic, Literal, TypeVar

from lightning import Callback
import lightning.pytorch as pl
from lightning.pytorch.profilers import PassThroughProfiler, Profiler
from lightning.pytorch.trainer.states import RunningStage
from lightning.pytorch.utilities import move_data_to_device
import torch
from torch import Tensor, optim
from torch.nn import Module, ModuleDict
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics.collections import MetricCollection
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchmetrics.metric import Metric

from lit_wsl.data.weights.base import WeightsEnum
from lit_wsl.data.weights.initializer import WeightInitializer, WeightInitMethod
from lit_wsl.training.augmentation import StageAugmentations
from lit_wsl.training.lightning_transform import LightningTransform
from lit_wsl.training.params import LightningModuleBackpropParams
from lit_wsl.training.stages import Stage
from lit_wsl.training.transforms import Compose, DataTransformFn
from lit_wsl.utils.batch import move_batch_to_device
from lit_wsl.utils.logger import get_logger


class BaseLightningModule[ConfigType, AuxTargetType, AuxPredictionType](pl.LightningModule):
    """Provide reusable model, metric, optimization, and callback infrastructure.

    Type Parameters:
        ConfigType: Model configuration type.
        AuxTargetType: Auxiliary target data type.
        AuxPredictionType: Auxiliary prediction data type.
    """

    @staticmethod
    def _iter_transform_modules(transform: DataTransformFn[Any, Any]) -> Iterable[Module]:
        if isinstance(transform, Module):
            yield transform
        elif isinstance(transform, Compose):
            for child in transform.transforms:
                yield from BaseLightningModule._iter_transform_modules(child)

    def __init__(
        self,
        config: ConfigType | None = None,
        metrics: dict[str, Metric | MetricCollection] | None = None,
        backprop_params: LightningModuleBackpropParams | None = None,
        weights: WeightsEnum | None = None,
        weight_init_type: WeightInitMethod | None = WeightInitMethod.KAIMING,
        progress: bool = False,
        transforms: DataTransformFn[Any, Any] | StageAugmentations[Any] | None = None,
        batch_transfer_fn: Callable[[Any, torch.device, int], Any] | None = None,
        transform_placement_strict: bool = True,
        aug_on_device: bool = False,
        callbacks: Sequence[Callback] | None = None,
        model: Module | None = None,
        loss_fn: Module | None = None,
        *args,
        **kwargs,
    ) -> None:
        """Initialize the Lightning module.

        Args:
            config: The model configuration.
            metrics: Dictionary of metrics to track.
            backprop_params: Backpropagation parameters.
            weights: Pre-trained weights to load. Takes precedence over config.weights.
            weight_init_type: Weight initialization method. Only used if weights are not provided.
            progress: Show download progress for weights.
            transforms: Data transforms to apply.
            batch_transfer_fn: Optional batch device-transfer override.
            transform_placement_strict: Reject transform placement that cannot be split around device transfer.
            aug_on_device: Treat transforms without placement metadata as post-transfer transforms.
            callbacks: Callbacks configured by this Lightning module.
            model: Optional preconstructed model for composition-based subclasses.
            loss_fn: Optional preconstructed loss or algorithm module.
            *args: Additional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.config = config
        resolved_model = model if model is not None else self.create_model(*args, **kwargs)
        resolved_loss = loss_fn if loss_fn is not None else self.create_loss(*args, **kwargs)
        if not isinstance(resolved_model, Module):
            raise TypeError("model must resolve to a torch.nn.Module")
        if not isinstance(resolved_loss, Module):
            raise TypeError("loss_fn must resolve to a torch.nn.Module")
        self.model = resolved_model
        self.loss_fn = resolved_loss

        self.train_metrics = MetricCollection(metrics or {}, prefix=f"{Stage.Training.name}_")
        self.valid_metrics = self.train_metrics.clone(prefix=f"{Stage.Validating.name}_")
        self.test_metrics = self.train_metrics.clone(prefix=f"{Stage.Testing.name}_")

        self.backprop_params = backprop_params or LightningModuleBackpropParams()
        self.weights = weights
        self.weight_init_type = weight_init_type
        self.progress = progress
        self.transforms = transforms
        self.batch_transfer_fn = batch_transfer_fn
        self.transform_placement_strict = transform_placement_strict
        self.aug_on_device = aug_on_device
        self._configured_callbacks = tuple(callbacks or ())
        self._transform_wrapper_cache: dict[RunningStage | None, LightningTransform[Any, Any, Any]] = {}
        self.transform_pipelines = ModuleDict()

        if isinstance(self.transforms, StageAugmentations) and self.transforms.module:
            for stage, pipeline in self.transforms.items():
                if not isinstance(pipeline, Module):
                    raise TypeError("Module mode requires every stage pipeline to be a torch.nn.Module.")
                self.transform_pipelines[f"stage_{stage.name.lower()}"] = pipeline
        elif isinstance(self.transforms, dict):
            for stage, pipeline in self.transforms.items():
                for index, module in enumerate(self._iter_transform_modules(pipeline)):
                    self.transform_pipelines[f"stage_{stage.name.lower()}_{index}"] = module
        elif self.transforms is not None:
            for index, module in enumerate(self._iter_transform_modules(self.transforms)):
                self.transform_pipelines[f"standalone_{index}"] = module

        self.internal_logger = get_logger(__name__)
        self.save_hyperparameters(
            {
                "config": config,
                "weight_init_type": weight_init_type,
                "progress": progress,
            }
        )
        self.init_weights()

    def init_weights(self) -> None:
        """Initialize the model weights."""
        if self.weights is not None:
            # Note: Conversion is already handled in get_state_dict() method
            weight_dict = self.weights.get_state_dict(progress=self.progress, weights_only=True)
            self.model.load_state_dict(weight_dict)
        elif self.weight_init_type:
            weight_init = WeightInitializer(self.weight_init_type)
            self.model.apply(weight_init)

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def create_model(self, *args, **kwargs) -> Module:
        """Create a model when no preconstructed model is supplied."""
        del args, kwargs
        raise NotImplementedError("Provide model or override create_model")

    def create_loss(self, *args, **kwargs) -> Module:
        """Create a loss module when no preconstructed loss is supplied."""
        del args, kwargs
        raise NotImplementedError("Provide loss_fn or override create_loss")

    def log_loggable_dict(self, metrics: dict[str, Any], **kwargs) -> None:
        """Log only scalar metrics, filtering out multi-element tensors.

        Some metrics like MeanAveragePrecision return multi-element tensors
        (e.g., 'classes') that cannot be logged directly. This method filters
        those out before logging.

        Args:
            metrics: Dictionary of metric names to values.
            **kwargs: Additional arguments to pass to log_dict.
        """
        loggable = {k: v for k, v in metrics.items() if not isinstance(v, Tensor) or v.numel() == 1}
        self.log_dict(loggable, **kwargs)

    def forward(self, batch: Any) -> Any:
        """Forward pass through the model.

        Args:
            batch: The input image batch.

        Returns:
            The output of the model.
        """
        return self.model(batch)

    def get_parameters(self) -> list[torch.nn.Parameter]:
        """Return deduplicated trainable parameters from model and loss modules."""
        unique: dict[int, torch.nn.Parameter] = {}
        for module in (self.model, self.loss_fn):
            for parameter in module.parameters():
                if parameter.requires_grad:
                    unique[id(parameter)] = parameter
        return list(unique.values())

    def configure_optimizers(self) -> tuple[list[optim.Optimizer], list[LRScheduler]]:
        """Configure optimizer and optional scheduler from backprop settings."""
        parameters = self.get_parameters()
        if not parameters:
            raise ValueError("model and loss modules must contain at least one trainable parameter")

        optimizer_params = dict(self.backprop_params.optimizer_params)
        if self.backprop_params.learning_rate is not None:
            optimizer_params["lr"] = self.backprop_params.learning_rate
        optimizer = self.backprop_params.optimizer(params=parameters, **optimizer_params)
        if not isinstance(optimizer, optim.Optimizer):
            raise TypeError("optimizer must return a torch Optimizer")

        if self.backprop_params.lr_scheduler is None:
            return [optimizer], []

        scheduler_params = (
            self.backprop_params.lr_scheduler_params(optimizer)
            if self.backprop_params.lr_scheduler_params is not None
            else {}
        )
        scheduler = self.backprop_params.lr_scheduler(optimizer=optimizer, **scheduler_params)
        if not isinstance(scheduler, LRScheduler):
            raise TypeError("lr_scheduler must return a torch LRScheduler")
        return [optimizer], [scheduler]

    def configure_callbacks(self) -> list[Callback]:
        """Return callbacks supplied during module construction."""
        return list(self._configured_callbacks)

    def _current_transform(self) -> DataTransformFn[Any, Any] | None:
        """Return current callable pipeline without applying it.

        Returns:
            Pipeline for current Lightning stage, a standalone callable, or
            `None` when stage configuration has no transform.
        """
        if isinstance(self.transforms, StageAugmentations):
            return self.transforms.get(self.trainer.state.stage)
        if isinstance(self.transforms, dict):
            return self.transforms.get(self.trainer.state.stage)
        if callable(self.transforms):
            return self.transforms
        return None

    def _current_transform_wrapper(self) -> LightningTransform[Any, Any, Any] | None:
        """Return configured wrapper for current stage and placement settings."""
        fallback_device = "meta" if self.aug_on_device else "cpu"

        if isinstance(self.transforms, StageAugmentations):
            wrapper = self.transforms.wrappers.get(self.trainer.state.stage)
            if wrapper is not None:
                wrapper.configure(
                    strict=self.transform_placement_strict,
                    fallback_device=fallback_device,
                    transfer_fn=self.batch_transfer_fn,
                )
                self._transform_wrapper_cache[self.trainer.state.stage] = wrapper
            return wrapper

        transform = self._current_transform()
        if transform is None:
            return None

        cache_key = self.trainer.state.stage if isinstance(self.transforms, dict) else None
        wrapper = self._transform_wrapper_cache.get(cache_key)
        if wrapper is None or wrapper.transform is not transform:
            wrapper = LightningTransform(
                transform,
                strict=self.transform_placement_strict,
                fallback_device=fallback_device,
                transfer_fn=self.batch_transfer_fn,
            )
            self._transform_wrapper_cache[cache_key] = wrapper

        wrapper.configure(
            strict=self.transform_placement_strict,
            fallback_device=fallback_device,
            transfer_fn=self.batch_transfer_fn,
        )
        return wrapper

    def perform_augmentation(
        self,
        batch: Any,
        dataloader_idx: int,
        phase: Literal["before", "after"] | None = None,
    ) -> Any:
        """Apply the requested transform phase for the current Lightning stage."""
        del dataloader_idx
        wrapper = self._current_transform_wrapper()
        return wrapper.apply(batch, phase) if wrapper is not None else batch

    def on_before_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply pre-transfer transforms before Lightning moves the batch."""
        wrapper = self._current_transform_wrapper()
        return wrapper.on_before_batch_transfer(batch, dataloader_idx) if wrapper is not None else batch

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply post-transfer transforms after Lightning moves the batch."""
        wrapper = self._current_transform_wrapper()
        return wrapper.on_after_batch_transfer(batch, dataloader_idx) if wrapper is not None else batch

    def transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        """Transfer a nested batch through the configured wrapper or fallback path."""
        wrapper = self._current_transform_wrapper()
        if wrapper is not None:
            return wrapper.transfer_batch_to_device(batch, device, dataloader_idx)
        return move_batch_to_device(batch, device, dataloader_idx, self.batch_transfer_fn)
