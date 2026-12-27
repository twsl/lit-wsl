from collections.abc import Iterable, Sequence
from typing import Any

from lightning.pytorch.trainer.states import RunningStage
import torch

from lit_wsl.training.lightning_transform import LightningTransform
from lit_wsl.training.transforms import (
    Compose,
    DataTransformFn,
    ModuleCompose,
)
from lit_wsl.training.transforms.transform_placement_resolver import DeviceTransformSplit


class _FixedPlacementTransform[InputT, OutputT]:
    def __init__(
        self,
        transform: DataTransformFn[InputT, OutputT],
        preferred_device: torch.device | str,
    ) -> None:
        self.transform = transform
        self._preferred_device = torch.device(preferred_device)

    @property
    def preferred_device(self) -> torch.device:
        return self._preferred_device

    def __call__(self, data: InputT) -> OutputT:
        return self.transform(data)


class StageAugmentations[DataT](dict[RunningStage, DataTransformFn[Any, Any]]):
    """Build callable transform pipelines for Lightning running stages.

    A stage container combines shared transforms with optional stage-specific
    transforms. Common transforms execute first for every configured stage,
    followed by transforms declared for that stage. A stage with no common or
    stage-specific transforms is omitted from this dictionary.

    Each stage pipeline is exposed as a callable dictionary value for direct use
    and is also held by ``wrappers`` for Lightning batch-transfer integration.
    Transform boundaries may change type; for example, a sample-to-sample
    transform may feed a sample-to-batch transform and then a batch-to-output
    transform.

    Args:
        common: Transform or ordered transforms applied to every configured stage.
        train: Transforms applied only during training.
        validate: Transforms applied only during validation.
        test: Transforms applied only during testing.
        predict: Transforms applied only during prediction.
        sanity_check: Transforms applied only during Lightning sanity checking.
        module: Require every transform to be a ``torch.nn.Module`` and compose
            stage pipelines with registered module children.

    Attributes:
        module: Whether stage pipelines use module composition.
        wrappers: Lightning wrappers keyed by running stage.

    Raises:
        TypeError: If a transform sequence contains a noncallable item or
            module mode receives a plain callable.

    Example:
        >>> stage_transforms = StageAugmentations(
        ...     common=[Resize((640, 640))],
        ...     train=[RandomHorizontalFlip(0.5)],
        ...     validate=[ClampBoundingBoxes()],
        ... )
        >>> train_transform = stage_transforms[RunningStage.TRAINING]
    """

    def __init__(
        self,
        common: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None = None,
        train: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None = None,
        validate: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None = None,
        test: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None = None,
        predict: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None = None,
        sanity_check: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None = None,
        *,
        module: bool = False,
    ) -> None:
        """Initialize shared and stage-specific transform pipelines.

        Args:
            common: Transform or ordered transforms shared by configured stages.
            train: Transforms used only during training.
            validate: Transforms used only during validation.
            test: Transforms used only during testing.
            predict: Transforms used only during prediction.
            sanity_check: Transforms used only during Lightning sanity checking.
            module: Compose stage pipelines as ``torch.nn.Module`` instances.

        Raises:
            TypeError: If pipeline input is invalid or module mode is violated.
        """
        super().__init__()
        self.module = module
        self.wrappers: dict[RunningStage, LightningTransform[Any, Any, Any]] = {}
        common_transforms = self._normalize(common)

        stage_inputs: list[tuple[RunningStage, list[DataTransformFn[Any, Any]]]] = [
            (RunningStage.TRAINING, self._normalize(train)),
            (RunningStage.VALIDATING, self._normalize(validate)),
            (RunningStage.TESTING, self._normalize(test)),
            (RunningStage.PREDICTING, self._normalize(predict)),
            (RunningStage.SANITY_CHECKING, self._normalize(sanity_check)),
        ]

        for stage, stage_transforms in stage_inputs:
            pipeline = common_transforms + stage_transforms
            if pipeline:
                callable_pipeline = self._compose(pipeline, module=module)
                self[stage] = callable_pipeline
                wrapper = LightningTransform(
                    callable_pipeline,
                    module=module,
                )
                self.wrappers[stage] = wrapper

    @staticmethod
    def _normalize(
        transforms_input: DataTransformFn[Any, Any]
        | LightningTransform[Any, Any, Any]
        | Sequence[DataTransformFn[Any, Any] | LightningTransform[Any, Any, Any]]
        | None,
    ) -> list[DataTransformFn[Any, Any]]:
        """Normalize optional transform input into a callable list.

        Args:
            transforms_input: One callable, callable sequence, or `None`.

        Returns:
            Ordered list of callable transforms.

        Raises:
            TypeError: If a sequence item is not callable.
        """
        if transforms_input is None:
            return []

        transforms_list = [transforms_input] if callable(transforms_input) else list(transforms_input)
        if not all(callable(transform) for transform in transforms_list):
            raise TypeError("All transforms must be callable.")

        normalized: list[DataTransformFn[Any, Any]] = []
        for transform in transforms_list:
            if isinstance(transform, LightningTransform):
                split = transform.split
                if split.before is not None:
                    if isinstance(split.before, torch.nn.Module):
                        normalized.append(split.before)
                    else:
                        normalized.append(_FixedPlacementTransform(split.before, "cpu"))
                if split.after is not None:
                    if isinstance(split.after, torch.nn.Module):
                        normalized.append(split.after)
                    else:
                        normalized.append(_FixedPlacementTransform(split.after, "meta"))
            else:
                normalized.append(transform)
        return normalized

    def _compose(
        self,
        stage_transforms: Iterable[DataTransformFn[Any, Any]],
        *,
        module: bool,
    ) -> DataTransformFn[Any, Any]:
        """Compose an ordered transform pipeline for one stage.

        Args:
            stage_transforms: Ordered transforms for one stage.
            module: Return a module-compose pipeline for module mode.

        Returns:
            One callable pipeline. Multiple transforms become `Compose` or
            `ModuleCompose`; a single transform remains unchanged.

        Raises:
            TypeError: If module mode receives a plain callable transform.
        """
        transforms_list = list(stage_transforms)
        if module:
            if not all(isinstance(transform, torch.nn.Module) for transform in transforms_list):
                raise TypeError("Module mode accepts only nn.Module transforms.")
            return ModuleCompose[Any, Any](transforms_list)
        if len(transforms_list) == 1:
            return transforms_list[0]
        return Compose[Any, Any](transforms_list)

    def wrapper_for(self, stage: RunningStage) -> LightningTransform[Any, Any, Any]:
        """Return the Lightning wrapper associated with a stage.

        Args:
            stage: Running stage whose wrapper is requested.

        Returns:
            Wrapper for configured stage pipeline.

        Raises:
            KeyError: If stage has no configured pipeline.
        """
        return self.wrappers[stage]

    def split(
        self,
        stage: RunningStage,
        *,
        strict: bool = True,
        fallback_device: torch.device | str = "cpu",
    ) -> DeviceTransformSplit[Any, Any, Any]:
        """Split a configured stage pipeline across batch transfer.

        Args:
            stage: Running stage whose pipeline should be split.
            strict: Raise for mixed device placement instead of keeping the full pipeline post-transfer.
            fallback_device: Device used for transforms without placement metadata.

        Returns:
            Pre-transfer and post-transfer transform phases.

        Raises:
            KeyError: If stage has no configured pipeline.
        """
        wrapper = self.wrapper_for(stage)
        wrapper.configure(strict=strict, fallback_device=fallback_device)
        return wrapper.split
