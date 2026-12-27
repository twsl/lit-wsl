from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import lightning.pytorch as pl
from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry
from lightning.pytorch.strategies import Strategy
from lightning.pytorch.utilities import move_data_to_device
import pytest
import torch
from torch import Tensor
from torch.utils.data import default_collate

from lit_wsl.data.dummy import DummyDataModule, DummyDataset
from lit_wsl.training.stages import Stage

COMPILE_OPTIONS_PARAMS = [
    {"mode": "default", "dynamic": True},
    {"mode": "default", "dynamic": False},
    {"mode": "reduce-overhead", "dynamic": True},
    {"mode": "reduce-overhead", "dynamic": False},
    {"mode": "max-autotune", "dynamic": True},
    {"mode": "max-autotune", "dynamic": False},
]


TrainerAccelerator = str | Literal["auto"] | Accelerator
TrainerDevices = int | list[int] | str
TrainerStrategy = str | Strategy


@dataclass(frozen=True)
class AcceleratorDevice:
    accelerator: str
    device: torch.device


def get_available_accelerators() -> list[str]:
    """Return available Lightning accelerator backends."""
    accelerators: list[str] = []

    for registered_name in AcceleratorRegistry.available_accelerators():
        try:
            accelerator = AcceleratorRegistry.get(registered_name)
            if accelerator.is_available():
                accelerators.append(accelerator.name())
        except (AttributeError, ImportError, ModuleNotFoundError, TypeError, ValueError):
            continue

    return sorted(accelerators, key=str)


def get_accelerator_devices() -> list[AcceleratorDevice]:
    """Pair available accelerators with their Torch device targets."""
    accelerator_devices: list[AcceleratorDevice] = []

    for registered_name in AcceleratorRegistry.available_accelerators():
        try:
            accelerator = AcceleratorRegistry.get(registered_name)
            if not accelerator.is_available():
                continue

            name = accelerator.name()
            try:
                devices = accelerator.get_parallel_devices([0])
            except (AttributeError, TypeError):
                try:
                    devices = accelerator.get_parallel_devices(1)
                except (AttributeError, TypeError):
                    devices = [torch.device(name)]

            device = devices[0] if devices else torch.device(name)
            accelerator_devices.append(AcceleratorDevice(name, device))
        except (AttributeError, ImportError, ModuleNotFoundError, TypeError, ValueError):
            continue

    return sorted(accelerator_devices, key=lambda pair: str(pair.accelerator))


ACCELERATOR_PARAMS = get_available_accelerators()
ACCELERATOR_DEVICE_PARAMS = get_accelerator_devices()
AVAILABLE_ACCELERATORS = ACCELERATOR_PARAMS


class ModelTester[LightningModuleType: pl.LightningModule, InputType: Tensor]:
    """Configure one Lightning model test suite.

    Stores model construction and dataset options, and provides reusable checks for
    initialization, compilation, serialization, training, testing, and prediction.
    """

    def __init__(
        self,
        model_factory: Callable[..., LightningModuleType],
        *,
        batch_size: int = 2,
        num_samples: int = 100,
        input_shape: tuple[int, ...] = (3, 64, 64),
        output_shape: tuple[int, ...] = (1,),
        compile_options: list[dict[str, Any]] | None = None,
        collate_fn: Callable[[list[InputType]], Any] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than 0")
        if num_samples < 1:
            raise ValueError("num_samples must be greater than 0")

        self.model_factory = model_factory
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.compile_options_params = compile_options or COMPILE_OPTIONS_PARAMS
        self._collate_fn = collate_fn
        self._trainer: pl.Trainer | None = None
        self._trainer_accelerator: TrainerAccelerator = "auto"
        self._trainer_devices: TrainerDevices = "auto"
        self._trainer_strategy: TrainerStrategy = "auto"

    def create_model(self) -> LightningModuleType:
        return self.model_factory()

    def get_input_sample(self, device: torch.device | None = None) -> InputType:
        datamodule = self.get_datamodule()
        batch = next(iter(datamodule.train_dataloader()))
        input_sample = batch[0] if isinstance(batch, (tuple, list)) else batch
        if device is not None:
            input_sample = move_data_to_device(input_sample, device)
        return input_sample

    def test_lightning_init(self, lightning_model: LightningModuleType) -> None:
        assert isinstance(lightning_model, pl.LightningModule)  # noqa: S101  # nosec B101

    def test_lightning_compile(self, lightning_model: LightningModuleType, compile_options: dict[str, Any]) -> None:
        model = torch.compile(lightning_model, **compile_options)
        assert model is not None  # noqa: S101  # nosec B101

    def test_lightning_save_load(self, lightning_model: LightningModuleType, tmp_path: Path) -> None:
        path = tmp_path / lightning_model.__class__.__name__
        torch.save(lightning_model, path)
        model = torch.load(path, weights_only=False)  # nosec B614
        model.eval()

        assert isinstance(model, lightning_model.__class__)  # noqa: S101  # nosec B101
        assert not model.training  # noqa: S101  # nosec B101
        assert model.state_dict().keys() == lightning_model.state_dict().keys()  # noqa: S101  # nosec B101
        for key, value in lightning_model.state_dict().items():
            assert torch.equal(model.state_dict()[key], value)  # noqa: S101  # nosec B101

    def get_dataset(self, stage: Stage, *args: Any, **kwargs: Any) -> DummyDataset:
        return DummyDataset(stage, self.input_shape, self.output_shape, num_samples=self.num_samples)

    def get_datamodule(self, *args: Any, **kwargs: Any) -> pl.LightningDataModule:
        return DummyDataModule(
            get_dataset=self.get_dataset,
            batch_size=self.batch_size,
            drop_last=True,
            collate_fn=self._collate_fn or self.collate_fn,
        )

    def collate_fn(self, batch_data: list[InputType]) -> Any:
        return default_collate(batch_data)

    def test_boring(
        self,
        lightning_model: LightningModuleType,
        accelerator: TrainerAccelerator = "auto",
        devices: TrainerDevices = "auto",
        strategy: TrainerStrategy = "auto",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        datamodule = self.get_datamodule()
        trainer = self.get_trainer(accelerator=accelerator, devices=devices, strategy=strategy)

        trainer.fit(lightning_model, datamodule=datamodule)
        trainer.test(lightning_model, datamodule=datamodule)

        results = trainer.predict(lightning_model, datamodule=datamodule)
        assert results is not None  # noqa: S101  # nosec B101

    def get_trainer(
        self,
        *,
        accelerator: TrainerAccelerator = "auto",
        devices: TrainerDevices = "auto",
        strategy: TrainerStrategy = "auto",
    ) -> pl.Trainer:
        if (
            self._trainer is None
            or self._trainer_accelerator != accelerator
            or self._trainer_devices != devices
            or self._trainer_strategy != strategy
        ):
            self._trainer = pl.Trainer(
                accelerator=accelerator,
                devices=devices,
                strategy=strategy,
                default_root_dir=Path.cwd(),
                limit_train_batches=1,
                limit_val_batches=1,
                limit_test_batches=1,
                limit_predict_batches=1,
                num_sanity_val_steps=0,
                max_epochs=1,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            self._trainer_accelerator = accelerator
            self._trainer_devices = devices
            self._trainer_strategy = strategy
        return self._trainer

    @property
    def trainer(self) -> pl.Trainer:
        return self.get_trainer()


class ModelTesterMixin[LightningModuleType: pl.LightningModule, InputType: Tensor](ABC):
    """Provide inherited Lightning test fixtures and test methods.

    Concrete test classes must override ``model_tester`` with a pytest fixture.
    Test classes should not define a constructor because pytest manages fixture setup
    and inheritance. Override the fixture to configure the model, shapes, data, and
    compile options for each test suite.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if not cls.__name__.startswith("Test"):
            raise TypeError(f"ModelTesterMixin test class must start with 'Test': {cls.__name__}")

        if "__init__" in cls.__dict__:
            raise TypeError("Test classes using ModelTesterMixin must not define a constructor")

    @pytest.fixture()
    @abstractmethod
    def model_tester(self) -> ModelTester[LightningModuleType, InputType]:
        """Return the configured tester for the concrete test class.

        This is the only required override. The inherited fixtures and test methods
        use the returned tester to create and exercise a Lightning model.
        """
        raise NotImplementedError("Define model_tester fixture in the concrete test class")

    @pytest.fixture()
    def lightning_model(
        self,
        model_tester: ModelTester[LightningModuleType, InputType],
    ) -> LightningModuleType:
        return model_tester.create_model()

    @pytest.fixture(
        params=COMPILE_OPTIONS_PARAMS,
        ids=lambda options: f"{options['mode']}-dynamic={options['dynamic']}".replace("_", "-"),
    )
    def compile_options(self, request: pytest.FixtureRequest) -> dict[str, Any]:
        return request.param

    @pytest.fixture(
        params=ACCELERATOR_DEVICE_PARAMS,
        ids=lambda pair: f"{pair.accelerator}-{pair.device}",
    )
    def accelerator_device(self, request: pytest.FixtureRequest) -> AcceleratorDevice:
        return request.param

    def test_lightning_init(
        self,
        model_tester: ModelTester[LightningModuleType, InputType],
        lightning_model: LightningModuleType,
    ) -> None:
        model_tester.test_lightning_init(lightning_model)

    def test_lightning_compile(
        self,
        model_tester: ModelTester[LightningModuleType, InputType],
        lightning_model: LightningModuleType,
        compile_options: dict[str, Any],
    ) -> None:
        model_tester.test_lightning_compile(lightning_model, compile_options)

    def test_lightning_save_load(
        self,
        model_tester: ModelTester[LightningModuleType, InputType],
        lightning_model: LightningModuleType,
        tmp_path: Path,
    ) -> None:
        model_tester.test_lightning_save_load(lightning_model, tmp_path)

    def test_boring(
        self,
        model_tester: ModelTester[LightningModuleType, InputType],
        lightning_model: LightningModuleType,
        accelerator_device: AcceleratorDevice,
    ) -> None:
        input_sample = model_tester.get_input_sample(accelerator_device.device)
        assert input_sample.device == accelerator_device.device  # noqa: S101  # nosec B101
        model_tester.test_boring(lightning_model, accelerator=accelerator_device.accelerator)
